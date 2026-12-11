# Model Card — Churn Classifier

> Etapa 4. Baseado em *Model Cards for Model Reporting* (Mitchell et al., 2019).
> Números extraídos de `models/metrics.json`, `reports/model_comparison.csv` e `docs/experiments.md`.

## Detalhes do modelo

- **Tipo:** `RandomForestClassifier` (campeão), dentro de um `Pipeline` do scikit-learn com o pré-processamento (`ColumnTransformer`).
- **Hiperparâmetros:** `n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `random_state=42`.
- **Pré-processamento:** numéricas com `SimpleImputer(median)` + `StandardScaler`; categóricas com `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`.
- **Artefato:** `models/churn_model.joblib` (pré-processamento + modelo em um único objeto, ~3,2 MB).
- **Limiar de decisão:** `0,23`, calibrado nas probabilidades *out-of-fold* do treino para maximizar a receita retida líquida. A API lê esse valor de `models/metrics.json`; a variável `CHURN_THRESHOLD` só sobrescreve.
- **Versão:** pacote `0.1.0`, release `v0.1.2`.
- **Framework:** scikit-learn. **Seed:** 42.

## Uso pretendido

- Priorizar clientes de uma operadora de telecom para ações de retenção (desconto, migração de plano, suporte).
- Saída: probabilidade de churn (`churn_probability`) e a classificação `churn = probabilidade >= limiar`.
- **Usuários previstos:** time de retenção/CRM e marketing.
- **Fora de escopo:** decisões automáticas sem revisão humana que afetem preço, contrato ou atendimento do cliente; uso em outros setores, países ou datasets sem novo treino e validação.

## Dados

- **Fonte:** Telco Customer Churn (IBM, Kaggle), 7.043 clientes, 19 features após a limpeza (`customerID` removido).
- **Classe positiva:** 26,54% de churn (1.869 de 7.043).
- **Split:** estratificado 80/20 com `SEED = 42` (5.634 treino / 1.409 holdout, 374 *churners* no holdout).
- **Validação:** `StratifiedKFold(5)` apenas no treino; o holdout foi usado uma única vez, na avaliação final.

## Métricas

### Holdout (n = 1.409), cada modelo no seu limiar ótimo calibrado no OOF

| Modelo | CV ROC-AUC (5-fold) | Holdout ROC-AUC | Holdout PR-AUC | Limiar | F1 | Precision | Recall |
|--------|---------------------|-----------------|----------------|--------|----|-----------|--------|
| Baseline (Regressão Logística) | 0,8461 ± 0,0125 | 0,8419 | 0,6338 | 0,28 | 0,6226 | 0,5177 | 0,7807 |
| **Random Forest (campeão)** | **0,8465 ± 0,0090** | **0,8430** | **0,6559** | **0,23** | 0,6142 | 0,4860 | **0,8342** |
| MLP (`MLPClassifier`) | 0,8410 ± 0,0119 | 0,8417 | 0,6356 | 0,24 | 0,6293 | 0,5144 | 0,8102 |

### Efeito do limiar no campeão (holdout)

| Limiar | Clientes abordados | *Churners* capturados (de 374) | Falsos positivos | Recall | Precision | Receita retida líquida |
|--------|--------------------|--------------------------------|------------------|--------|-----------|------------------------|
| 0,50 (padrão) | 286 | 193 | 93 | 0,5160 | 0,6748 | US$ 18.101,22 |
| **0,23 (calibrado)** | **642** | **312** | **330** | **0,8342** | **0,4860** | **US$ 22.371,93** |

- **Métrica de negócio:** receita retida líquida = receita salva − custo da campanha, com as premissas de `src/churn/config.py` (LTV de 6 meses, 30% de sucesso na retenção, US$ 30 por ação).
- Com limiar 0,23 o campeão gera +US$ 15.655,11 sobre abordar todos os clientes (*Target-All*, US$ 6.716,82) e +US$ 4.270,71 sobre o limiar padrão 0,50.

## Limitações

- **Diferença pequena entre os modelos:** o Random Forest venceu a Regressão Logística por 0,0004 de ROC-AUC na CV. No holdout, a Regressão Logística teve receita líquida e ROI maiores (US$ 23.335,65, ROI 1,38x, contra US$ 22.371,93 e 1,16x). O campeão não foi trocado depois de olhar o holdout, para evitar viés de seleção.
- **Sobreajuste moderado:** gap de 0,0737 entre ROC-AUC de treino e validação no Random Forest (0,0034 na Regressão Logística).
- **Probabilidades não calibradas:** a saída do Random Forest é um *score* de ranking, não uma probabilidade calibrada. Não use `churn_probability` como chance real de cancelamento sem calibração (Platt ou isotônica).
- **Muitos falsos positivos no limiar 0,23:** cerca de metade dos clientes abordados (330 de 642 no holdout) não cancelaria. Isso é intencional, porque perder um *churner* custa mais que uma ação de retenção, mas depende das premissas de negócio.
- **Limiar depende das premissas:** se o custo da ação, a taxa de sucesso ou o LTV mudarem, o limiar ótimo muda e precisa ser recalculado.
- **Dados:** uma única foto de clientes de uma operadora, sem dimensão temporal. O modelo não capta sazonalidade nem mudanças de preço ou de planos (*concept drift*).
- **Avaliação offline apenas:** o ganho financeiro é uma simulação no holdout, não o resultado de uma campanha real.

## Vieses e considerações éticas

- **Idade:** na EDA, clientes com `SeniorCitizen = Yes` têm 41,68% de churn, contra 23,61% dos demais. O modelo tende a direcionar mais ações a esse grupo. Isso pode ser desejável (mais retenção) ou indesejável (abordagens comerciais mais insistentes com idosos), e depende do tipo de ação.
- **Gênero:** a taxa de churn é equilibrada entre gêneros (26,92% contra 26,16%).
- **Desempenho por grupo ainda não medido:** recall, precisão e taxa de abordagem por `gender` e `SeniorCitizen` não foram calculados nesta versão.
- As features `gender` e `SeniorCitizen` entram no modelo. Removê-las não elimina o viés sozinho, porque outras variáveis podem funcionar como substitutas.

## Recomendações

- Usar o modelo para priorizar a fila do time de retenção, com revisão humana, e não para decisões automáticas.
- Antes de uso real, medir recall, precisão e taxa de abordagem por `gender` e `SeniorCitizen` e definir uma diferença máxima aceitável.
- Calibrar as probabilidades e testar a seleção do campeão diretamente pela receita líquida na CV (próximos passos registrados em `docs/experiments.md`).
- Recalcular o limiar sempre que as premissas de negócio mudarem e retreinar quando houver drift nas features principais (`Contract`, `tenure`, `InternetService`, `MonthlyCharges`).
- Monitorar em produção: taxa de churn prevista contra a realizada, retorno das campanhas, latência e erros da API.
