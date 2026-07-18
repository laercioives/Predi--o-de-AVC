import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, 
    f1_score, classification_report
)
# Certifique-se de ter o xgboost instalado: pip install xgboost
import xgboost as xgb

# ==========================================
# 1. CARREGAMENTO E PRÉ-PROCESSAMENTO DO DATASET
# ==========================================
Dados = pd.read_csv('AVC.csv');
#Elimina dados ausentes 
Dados = Dados[Dados["smoking_status"] != 99]


# ---------------------------------------------------------------------

# Separando variáveis preditoras (X) e a variável alvo (y)
X = df.drop(columns=['class'])
y = df['class']

# Codificação de variáveis categóricas (Strings para Números)
categorical_cols = X.select_dtypes(include=['object']).columns
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Separação em treino e teste (mantendo a proporção da classe com stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# 2. CONFIGURAÇÃO DO XGBOOST E GRID SEARCH
# ==========================================

# Como o dataset é 98x2, calculamos o peso ideal para a classe positiva
# scale_pos_weight = total_negativos / total_positivos
num_neg = np.sum(y_train == 0)
num_pos = np.sum(y_train == 1)
scale_weight = num_neg / num_pos

# Instanciando o classificador base
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic', 
    eval_metric='auc', 
    scale_pos_weight=scale_weight,
    random_state=42
)

# Grade de parâmetros para calibrar (GridSearch)
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200],
    'subsample': [0.8, 1.0]
}

# Validação cruzada de 5 pastas estratificada
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Configurando o Grid Search focando na métrica ROC-AUC devido ao desbalanceamento
grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# Treinando o modelo e buscando os melhores parâmetros
print("Iniciando o Grid Search com 5-Fold Cross Validation...")
grid_search.fit(X_train, y_train)

# Melhor modelo encontrado
best_model = grid_search.best_estimator_
print(f"\nMelhores Parâmetros: {grid_search.best_params_}")

# ==========================================
# 3. PREDIÇÃO E EXTRAÇÃO DE MÉTRICAS
# ==========================================

# Predições no conjunto de teste
y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

# Cálculo das métricas base
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)
f1 = f1_score(y_test, y_pred)

# Matriz de Confusão para Sensibilidade e Especificidade
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

sensibilidade = tp / (tp + fn)  # Também conhecida como Recall
especificidade = tn / (tn + fp)

# Exibindo os resultados na tela
print("\n" + "="*40)
print("       MÉTRICAS DE AVALIAÇÃO (TESTE)   ")
print("="*40)
print(f"Acurácia:        {acc:.4f}")
print(f"aucROC:          {auc:.4f}")
print(f"Sensibilidade:   {sensibilidade:.4f} (Recall da classe 1)")
print(f"Especificidade:  {especificidade:.4f}")
print(f"F1-Score:        {f1:.4f}")
print("="*40)

# ==========================================
# 4. GRÁFICO DE IMPORTÂNCIA DAS VARIÁVEIS
# ==========================================
importances = best_model.feature_importances_
feature_names = X.columns

# Criando um DataFrame para ordenar as variáveis
df_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=df_importance, palette='viridis')
plt.title('Importância das Variáveis - XGBoost Calibrado', fontsize=14, fontweight='bold')
plt.xlabel('Ganho Relativo (Importance)', fontsize=12)
plt.ylabel('Variáveis', fontsize=12)
plt.tight_layout()
plt.show()