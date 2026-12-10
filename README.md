# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto prático de Machine Learning voltado à identificação de transações fraudulentas em um cenário de alto desbalanceamento de classes, cobrindo da análise exploratória à explicabilidade do modelo com SHAP.

## 1. O Problema e o Desbalanceamento

A base utilizada contém **284.807 transações reais de cartão de crédito**, sendo:
- **99,83%** transações legítimas (`Class = 0`)
- **0,17%** transações fraudulentas (`Class = 1`)

Em um cenário tão desbalanceado, a **acurácia engana**: um modelo que classificasse todas as transações como "não fraude" teria 99,83% de acurácia, mas não detectaria nenhuma fraude real.

Por isso, a avaliação foca na **classe de fraude (`1`)**, usando métricas adequadas para eventos raros:
- **Recall:** de todas as fraudes reais, quantas o modelo conseguiu capturar?
- **Precision:** das transações marcadas como fraude, quantas eram realmente fraude?
- **F1-Score:** equilíbrio harmônico entre Precision e Recall.
- **PR-AUC (`average_precision_score`):** área sob a curva Precision-Recall, mais informativa que a curva ROC em bases muito desbalanceadas.

## 2. Preparação dos Dados

- **Leitura direta da base:** o dataset é carregado diretamente pela URL pública no Google Storage (`creditcard.csv`), sem versionar o arquivo CSV no repositório.
- **Checagem de integridade:** verificado que não há valores nulos (`0` valores ausentes).
- **Redução de assimetria (`log1p`):** como a coluna `Amount` apresenta grande assimetria (mediana de `22,00`, média de `88,35` e máximo de `25.691,16`), foi aplicada a transformação `np.log1p(Amount)` criando `Amount_log`, seguida da remoção da coluna `Amount` original para evitar redundância.
- **Separação estratificada:** divisão em **70% treino** (199.364 registros) e **30% teste** (85.443 registros, sendo 148 fraudes) com `stratify=y` e `random_state=42`, preservando a proporção de 0,17% de fraudes nos dois conjuntos.
- **Prevenção de vazamento (*data leakage*):** tanto a padronização (`StandardScaler`) quanto as técnicas de balanceamento (`RandomUnderSampler` e `SMOTE`) foram encapsuladas dentro de `Pipeline` (`sklearn` / `imblearn`), garantindo que aprendam apenas com o conjunto de treino e nunca com o conjunto de teste.

## 3. Comparação entre os Modelos

Todos os modelos foram avaliados sob o mesmo protocolo no conjunto de teste (`85.443` transações, `148` fraudes), com foco na **classe 1 (Fraude)**:

| Modelo | Limiar | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (`scale_pos_weight=10`)** | 0,5 | **0,94** | 0,78 | **0,85** | 0,9687 | **0,8397** |
| **XGBoost (limiar 0,3) — modelo final** | 0,3 | 0,91 | 0,79 | 0,84 | 0,9687 | **0,8397** |
| **XGBoost (GridSearchCV)** | 0,5 | 0,80 | **0,80** | 0,80 | 0,9677 | 0,8107 |
| **Random Forest (`class_weight="balanced"`)** | 0,5 | 0,84 | 0,76 | 0,80 | 0,9683 | 0,7881 |
| **Regressão Logística (Baseline)** | 0,5 | 0,86 | 0,62 | 0,72 | 0,9566 | 0,7095 |
| **Regressão Logística (limiar 0,3)** | 0,3 | 0,80 | 0,66 | 0,72 | 0,9566 | 0,7095 |
| **Regressão Logística + SMOTE** | 0,5 | 0,06 | 0,87 | 0,12 | 0,9669 | 0,7061 |
| **Regressão Logística + Undersampling** | 0,5 | 0,06 | 0,88 | 0,11 | 0,9710 | 0,5471 |

**Principais aprendizados:**
- **Undersampling e SMOTE** aumentaram bastante o Recall (`0,88` e `0,87`), mas derrubaram a Precisão para `0,06`, gerando um volume inviável de falsos positivos. Ainda assim, o PR-AUC mostrou que o SMOTE (`0,7061`) preservou muito mais informação que o Undersampling (`0,5471`).
- **XGBoost (`scale_pos_weight=10`)** obteve o melhor desempenho geral (**PR-AUC `0,8397`**).
- O **GridSearchCV** otimizando por `recall` (melhores parâmetros: `max_depth=3`, `n_estimators=50`, `scale_pos_weight=10`) elevou o Recall para `0,80`, mas derrubou a Precisão para `0,80`. Por isso, o **XGBoost com limiar `0,3`** oferece o melhor equilíbrio para o critério adotado.

## 4. Limiar de Decisão e Explicabilidade (SHAP)

### Limiar de decisão
- **Limiar escolhido: `0,3` no XGBoost.**
- **Critério:** o custo de uma fraude não detectada (prejuízo financeiro e perda de confiança do cliente) é maior do que o custo de um alerta falso (revisão manual ou confirmação com o cliente), então o Recall foi priorizado.
- **Evidência:** no XGBoost, reduzir o limiar de `0,5` para `0,3` elevou o Recall de `0,78` para `0,79` e reduziu a Precisão de `0,94` para `0,91`, mantendo o F1 praticamente estável (`0,85` → `0,84`). Na Regressão Logística, a mesma mudança teve efeito maior (Recall `0,62` → `0,66`), pois o XGBoost gera probabilidades mais concentradas perto de 0 ou 1.
- ROC-AUC e PR-AUC não mudam com o limiar, pois avaliam o modelo considerando todos os pontos de corte possíveis.

### O que o SHAP mostrou
A explicabilidade do modelo XGBoost foi dividida em duas visões:
- **Análise Global (`shap.plots.bar`):** no geral, **`V4`** (+1,60) e **`V14`** (+1,37) são as variáveis com maior impacto médio nas decisões do modelo, seguidas por `V12`, `V10` e `V3`.
- **Análise Individual (`shap.plots.waterfall`):** analisando a transação fraudulenta real de índice **`43204`** (classificada com probabilidade `1,0000`), as variáveis **`V14`** (`-8,592`, impacto `+7,26`) e **`V4`** (`9,195`, impacto `+2,34`), somadas a `V17`, `V12` e `V10`, foram os principais fatores que empurraram a previsão para fraude — enquanto apenas `V13` (`-0,95`) atuou em sentido contrário.

## 5. O que foi mudado em relação ao roteiro da Expert

- **Eliminação de vazamento de dados:** a coluna `Amount` original foi removida após a criação de `Amount_log`, e o `StandardScaler` foi aplicado exclusivamente dentro de `Pipeline` (ajustado somente no treino).
- **Protocolo único de avaliação com PR-AUC:** criada a função `avaliar_modelo` para padronizar a avaliação de todos os modelos no mesmo `X_test`, adicionando o cálculo de **PR-AUC** e consolidando tudo em uma tabela comparativa final.
- **Testes práticos de Undersampling e SMOTE sem vazamento:** ambos foram avaliados com `imblearn.pipeline.Pipeline` aplicados apenas no treino e comparados diretamente com o baseline.
- **Ajuste de limiar também no modelo final:** além da Regressão Logística, o limiar `0,3` foi testado no XGBoost, e a escolha foi justificada pelo custo assimétrico entre fraude não detectada e alerta falso.
- **Avaliação do `GridSearchCV` no teste:** incluído `scale_pos_weight` na busca de hiperparâmetros e avaliado o `best_estimator_` no conjunto de teste.
- **SHAP Global + Individual:** além do gráfico global de importância média, foi incluído o gráfico `waterfall` explicando uma fraude individual real.

## 6. Estrutura e Como Executar

- `deteccao_de_anomalias_em_transacoes_de_credito.ipynb`: notebook completo com todas as saídas, tabelas e gráficos salvos.

Para executar no **Google Colab**:
1. Abra o arquivo `.ipynb` no Google Colab.
2. Execute **Ambiente de execução → Executar tudo**.
3. O dataset será baixado automaticamente via URL na primeira célula de código.
