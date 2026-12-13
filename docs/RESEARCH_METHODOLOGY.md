# Research Methodology

## 1. Core Research Question
> *"Can causal treatment-effect estimation improve customer retention campaign allocation compared with conventional churn-risk-based targeting?"*

## 2. Sign & Estimand Conventions (Strict Consistency)
Let $Y \in \{0, 1\}$ denote 2-month churn ($1 = \text{churn}$, $0 = \text{retained}$) and $T \in \{0, 1\}$ denote retention call assignment.
- **Churn Effect (Outcome Space):**
  $$\tau_{\text{churn}}(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$$
  Negative $\tau_{\text{churn}}(x) < 0$ means the intervention **reduces** churn.
- **Retention Uplift (Business Benefit Space):**
  $$u(x) = -\tau_{\text{churn}}(x) = P(Y=0 \mid T=1, X=x) - P(Y=0 \mid T=0, X=x)$$
  Positive $u(x) > 0$ means the intervention **increases** retention probability (desired effect).

All uplift curves, Qini coefficients, AUUC, Uplift@K, and retention optimization policies rank customers by descending retention uplift $u(x)$ (equivalently ascending $\tau_{\text{churn}}(x)$), while also reporting $\tau_{\text{churn}}(x)$ explicitly in causal impact tables so signs are never ambiguous.

## 3. Data Splitting & Leakage Prevention
- **Stratification Key:** Joint 4-class key $S = 2T + Y \in \{0, 1, 2, 3\}$ with `shuffle=True, random_state=42`.
- **Splits:**
  - **Train+Val Pool (80%, n=9,516):** Used for 5-fold stratified out-of-fold (OOF) model selection, calibration assessment, and cross-fitted nuisance estimation.
  - **Untouched Holdout Test Set (20%, n=2,380):** Locked until all model hyperparameters and thresholds are finalized; used strictly for unbiased evaluation of churn metrics, Qini/AUUC, Uplift@K, and doubly robust policy value.
- **Preprocessing Fit:** Imputation (if unseen missing data arrives at inference), constant-column removal (`PC160`, `FACTOR3`), scaling (`RobustScaler`), and categorical encoding (`OneHotEncoder` / `OrdinalEncoder`) are fit **exclusively** on training folds inside `sklearn` pipelines.

## 4. Model Families
### A. Conventional Churn Prediction ($P(Y=1 \mid X)$)
1. **Logistic Regression** (L2-regularized, balanced class-weight & calibrated variants)
2. **Random Forest Classifier**
3. **XGBoost Classifier**
4. **LightGBM Classifier**
Evaluation: Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix, Brier Score, Expected Calibration Error (ECE).
*Guardrail:* High ROC-AUC measures predictive risk ranking, **not** causal intervention effectiveness.

### B. Uplift Modelling ($u(x) = -\tau(x)$)
1. **S-Learner:** Single LightGBM/XGBoost model trained on $(X, T) \mapsto Y$; $\hat{u}(x) = \hat{\mu}(x, 0) - \hat{\mu}(x, 1)$.
2. **T-Learner:** Separate outcome models $\hat{\mu}_0(x)$ on control ($T=0$) and $\hat{\mu}_1(x)$ on treated ($T=1$); $\hat{u}(x) = \hat{\mu}_0(x) - \hat{\mu}_1(x)$.
3. **X-Learner:** Two-stage propensity-weighted imputed treatment effect estimator (Künzel et al., 2019), well-suited to our 75.7% / 24.3% treatment imbalance.
4. **Uplift Random Forest:** Tree-based uplift forest splitting directly on distributional divergence between treated and control retention rates (CausalML `UpliftRandomForestClassifier` or KL/ED divergence uplift forest).
5. **Causal Forest (`CausalForestDML`):** EconML Double Machine Learning Causal Forest with 5-fold cross-fitting (`cv=5`), propensity nuisance $\hat{e}(X) = P(T=1|X)$ (with positivity clipping $[0.05, 0.95]$), outcome nuisance $\hat{m}(X) = \mathbb{E}[Y|X]$, honest splitting, and asymptotic confidence intervals `effect_interval(alpha=0.05)`.

### C. Causal Assumptions & Validation
1. **Unconfoundedness (Ignorability):** Assessed via covariate balance (Standardized Mean Differences before/after IPW) and domain structure of randomized/stratified campaign assignment.
2. **Positivity (Overlap):** Verified via empirical propensity distribution $\hat{e}(X) \in [0.05, 0.95]$ and sensitivity checks under propensity trimming.
3. **SUTVA (No Interference):** Individual customer accounts assumed independent within the 2-month observation window.

## 5. Customer Segmentation (Causal + Baseline Risk)
Using baseline control churn risk $\hat{p}_0(x) = P(Y=1 \mid T=0, X=x)$, retention uplift $\hat{u}(x)$, and standard error $\widehat{\text{SE}}(\hat{u}(x))$:
- **Persuadables:** $\hat{u}(x) > \delta_{\text{pos}}$ (e.g., $+0.005$ or statistically positive above cost-to-LTV breakeven threshold).
- **Sleeping Dogs:** $\hat{u}(x) < -\delta_{\text{neg}}$ (intervention increases churn risk).
- **Sure Things:** $|\hat{u}(x)| \le \delta$ and $\hat{p}_0(x) < p_{\text{risk}}$ (low baseline churn, negligible treatment gain).
- **Lost Causes:** $|\hat{u}(x)| \le \delta$ and $\hat{p}_0(x) \ge p_{\text{risk}}$ (high baseline churn, unresponsive to call).

## 6. Evaluation & Research Experiments
- **Uplift & Policy Metrics:** Qini curve & Qini coefficient, AUUC, Uplift@K ($K \in \{10\%, 20\%, 30\%, 50\%\}$), IPW/Doubly Robust Policy Value:
  $$\hat{V}_{\text{DR}}(\pi) = \frac{1}{n} \sum_{i=1}^n \left[ \hat{\mu}(X_i, \pi(X_i)) + \frac{\mathbb{I}(T_i = \pi(X_i))}{\hat{p}(T_i \mid X_i)} (Y_i - \hat{\mu}(X_i, T_i)) \right]$$
- **Advanced Research Suite:**
  1. **Targeting Benchmark:** Churn-risk targeting vs. Causal Forest uplift targeting vs. Random targeting across budgets $10\%..100\%$.
  2. **Sensitivity Analysis:** Propensity clipping thresholds, uplift threshold variations, and Rosenbaum/omitted-confounder sensitivity bounds.
  3. **Ablation Experiments:** PC-only vs. Factor-only vs. Full features; S/T/X vs. CausalForestDML nuisance learner comparison.
  4. **Stability Analysis:** Variance of ATE, Qini, and top-20% Persuadable overlap across 5 random seeds / bootstrap resamples.
