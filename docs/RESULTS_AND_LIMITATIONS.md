# Experimental Results & Limitations

All metrics below are observed directly on the Orange Belgium Customer Churn Uplift Dataset (`n = 11,896`, `178` raw features, `176` active features after excluding constant `FACTOR3` and near-zero-variance `PC160`), evaluated using a shuffled joint `(t, y)` stratified split (`60% train / 20% val` development pool for 5-fold cross-validation; `20%` untouched holdout test set `n = 2,380`).

## 1. Conventional Churn Prediction Results (Untouched Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | 0.9269 | 0.2195 | 0.4390 | 0.2927 | **0.8674** | 0.2454 | **0.0297** | 0.0107 |
| **LightGBM Classifier** | 0.8878 | 0.1799 | **0.6341** | 0.2803 | 0.8615 | **0.2526** | 0.0302 | 0.0161 |
| **Logistic Regression** | **0.9319** | **0.2260** | 0.4024 | 0.2895 | 0.8469 | 0.2209 | 0.0303 | 0.0042 |
| **Random Forest** | 0.9244 | 0.1449 | 0.2439 | 0.1818 | 0.8170 | 0.1185 | 0.0319 | **0.0025** |

*Key Guardrail:* While XGBoost (`0.8674`) and LightGBM (`0.8615`) strongly discriminate baseline churn risk, **high ROC-AUC does not measure or prove causal intervention effectiveness**.

## 2. Uplift & Causal Inference Benchmark (Untouched Test Set)

| Model | Qini Coeff | AUUC | Uplift@10% | Uplift@20% | Uplift@30% | DR Policy Gain vs None |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **X-Learner (Propensity-Weighted)** | **0.00486** | **0.0077** | +0.73 pp | +1.71 pp | +2.72 pp | **+0.844 pp** |
| **T-Learner (LightGBM)** | 0.00360 | 0.0060 | +3.21 pp | +2.78 pp | +2.60 pp | +0.776 pp |
| **Uplift Random Forest (Honest GRF)** | 0.00289 | 0.0051 | **+3.40 pp** | **+2.92 pp** | **+3.48 pp** | +0.252 pp |
| **Causal Forest DML (EconML)** | 0.00281 | 0.0050 | -0.76 pp | +0.68 pp | +2.03 pp | +0.599 pp |
| **S-Learner (LightGBM)** | 0.00152 | 0.0034 | +2.00 pp | +1.33 pp | +0.76 pp | +0.000 pp |

- **CausalForestDML Test ATE (Retention Uplift):** `+0.249 pp` (`95% CI: [-2.429 pp, +2.926 pp]`), consistent with the unadjusted benchmark ATE of `+0.275 pp` (`3.638%` control churn vs. `3.363%` treated churn).
- **Four-Quadrant Customer Segmentation (`n = 11,896`):**
  - **Sure Things:** 7,666 (64.4%)
  - **Persuadables:** 2,981 (25.1%)
  - **Sleeping Dogs:** 938 (7.9%)
  - **Lost Causes:** 311 (2.6%)

## 3. Answering the Core Research Question
> *"Can causal treatment-effect estimation improve customer retention campaign allocation compared with conventional churn-risk-based targeting?"*

Evaluated on the untouched test cohort (`n = 2,380`) under a `$5,000` budget (`$15` outreach cost → `333` customers targeted, `13.99%` coverage, `$350` simulated LTV):

| Targeting Policy | Targeted | Sim. Incremental Retained | Sim. Net Business Value | Doubly Robust Empirical Gain vs. Treat-None |
| :--- | :---: | :---: | :---: | :---: |
| **Causal Uplift Policy** | 333 | **+3.55 customers** | -$3,753 | **+0.0444 pp (+1.06 empirical retained)** |
| **Conventional Churn-Risk** | 333 | +1.22 customers | -$4,569 | -0.1572 pp (-3.74 empirical retained) |
| **Random Targeting** | 333 | +0.76 customers | -$4,730 | -0.1242 pp (-2.96 empirical retained) |

**Conclusion:** Yes—causal uplift targeting outperforms conventional churn-risk targeting on both simulated incremental retention (`+3.55` vs. `+1.22` customers) and Doubly Robust empirical policy gain (`+0.044 pp` vs. `-0.157 pp`). Targeting high-churn customers indiscriminately wastes outreach budget on **Lost Causes** and inadvertently triggers churn among **Sleeping Dogs**. At `$15/call` and `$350 LTV`, an average uplift near `+0.25 pp` yields negative net ROI unless targeting is tightly focused or unit call cost is lower / customer LTV is higher (which users can explore interactively in the Business Simulator).

## 4. Ablation, Sensitivity & Stability Findings
- **Ablation (`CausalForestDML`):** Full active features (`176`) achieve test Qini `+0.00153` and Uplift@20% `+2.17%`, outperforming PCA-only (`Qini -0.00160`) and Factor-only (`Qini -0.00075`), proving interaction between continuous usage PCA components and categorical contract/tariff factors matters for treatment heterogeneity.
- **Propensity Trimming Sensitivity:** Doubly Robust policy gain remains stable across clipping thresholds (`[0.01, 0.99]` → `+0.599 pp` through `[0.15, 0.85]` → `+0.629 pp`).
- **Multi-Seed Stability:** Across seeds `{42, 101, 202}`, `CausalForestDML` ATE is `+0.211 ± 0.115 pp` with `20.1%` mean top-20% Jaccard overlap—reflecting realistic low signal-to-noise ratio in rare-churn (`3.43%`) uplift estimation.

## 5. Limitations
1. **Rare Outcome & Statistical Power:** With only `408` churn events across `11,896` records (`3.43%`) and a modest average effect (`~0.25 pp`), individual CATE confidence intervals frequently span zero.
2. **Covariate-Dependent Assignment:** Shuffled 5-fold propensity ROC-AUC is `~0.64`, meaning treatment assignment is not uniformly random; causal inference relies on unconfoundedness given the observed 176 active features.
3. **Single Binary Intervention:** The dataset records only binary retention call assignment (`t ∈ {0, 1}`). Multi-tier discounts, call scripts, and LTV/ROI figures in the Business Simulator are configurable business assumptions layered on top of estimated call CATEs, not observed multi-arm experiments.
4. **Anonymized Features:** `PC1`–`PC160` and `FACTOR1`–`FACTOR18` protect Orange Belgium subscriber privacy, preventing semantic domain naming of latent variables.
