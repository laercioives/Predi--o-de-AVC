# Predição de Acidente Vascular Cerebral (AVC) utilizando Machine Learning 🧠📊

Este repositório apresenta o desenvolvimento de um modelo preditivo baseado em inteligência artificial para identificar o risco de Acidente Vascular Cerebral (AVC) em pacientes. O projeto utiliza o algoritmo estatístico **XGBoost** otimizado para lidar com dados clínicos complexos.

---

## 📋 Sobre o Dataset e Variáveis

O conjunto de dados original passou por uma etapa de limpeza, onde foram removidos os registros ausentes (como os marcados com o código `99` na coluna de tabagismo). Após o tratamento, o dataset final conta com **30.108 linhas**.

As variáveis utilizadas no modelo e suas respectivas traduções/significados são:

| Variável Original | Tradução / Significado | Tipo de Dado |
| :--- | :--- | :--- |
| **gender** | Gênero (Masculino/Feminino) | Categórico |
| **age** | Idade | Numérico |
| **hypertension** | Hipertensão (Se o paciente possui diagnóstico) | Binário (0 ou 1) |
| **heart_disease** | Doença Cardíaca (Presença de cardiopatia) | Binário (0 ou 1) |
| **ever_married** | Já foi casado? (Sim/Não) | Categórico |
| **work_type** | Tipo de Trabalho (Privado, autônomo, governamental, etc.) | Categórico |
| **Residence_type** | Tipo de Residência (Urbana ou Rural) | Categórico |
| **avg_glucose_level** | Nível Médio de Glicose no sangue | Numérico |
| **bmi** | IMC (Índice de Massa Corporal) | Numérico |
| **smoking_status** | Histórico de Tabagismo | Categórico |
| **class** | Variável Alvo (Ocorrência ou não de AVC) | Binário (0 ou 1) |

---

## ⚙️ Abordagem Técnica e Modelagem

Para garantir a robustez estatística e evitar o *overfitting* (sobreajuste), a modelagem seguiu os seguintes passos:

1. **Algoritmo Base:** Foi utilizado o **XGBoost (Extreme Gradient Boosting)**, um classificador baseado em árvores de decisão impulsionadas por gradiente, reconhecido pelo alto desempenho em dados tabulares.
2. **Validação Cruzada (Cross-Validation):** Implementação de validação cruzada em **5 pastas (5-Fold CV)**, garantindo que o modelo fosse testado em múltiplos subconjuntos dos dados.
3. **Otimização de Hiperparâmetros:** Utilização de **GridSearchCV** para varrer o espaço de parâmetros do XGBoost e selecionar a combinação ótima para o problema.

---

## 📊 Resultados do Modelo

O modelo final apresentou métricas sólidas, com especial destaque para a capacidade de identificar corretamente os pacientes em risco (alta sensibilidade):

*   **Acurácia Global:** 71,02%
*   **AUC-ROC (Área sob a Curva ROC):** 0,8575 *(Indica excelente capacidade de separação entre as classes)*
*   **Sensibilidade (Recall da Classe 1):** 84,38% *(Métrica crítica para a saúde, mostrando que o modelo captura a grande maioria dos potenciais casos de AVC)*
*   **Especificidade:** 70,73%

### 🔍 Importância das Variáveis (Feature Importance)

A análise da importância das variáveis gerada pelo modelo revelou que a **Idade (age)** é a variável preditora mais importante para a ocorrência de um AVC, seguida pelas variáveis metabólicas e condições crônicas de saúde. Esse resultado corrobora fortemente com as evidências epidemiológicas da literatura médica atual.

---

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/1284eb38-6d5c-4a64-8092-289862bedbf1" />

## 📂 Como Executar este Repositório

1. Clone o repositório:
   ```bash
   git clone [https://github.com/seu-usuario/nome-do-repositorio.git](https://github.com/seu-usuario/nome-do-repositorio.git)
