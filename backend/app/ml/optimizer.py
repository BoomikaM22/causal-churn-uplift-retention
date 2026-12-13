"""Budget-constrained, cost-sensitive retention policy optimization and business simulation."""

from typing import Any
import numpy as np
import pandas as pd

from app.ml.metrics import compute_dr_policy_value


RECOMMENDED_ACTIONS = {
    "Persuadables": "Prioritize Retention Call",
    "Sure Things": "No Intervention Needed",
    "Lost Causes": "Do Not Target (Low ROI)",
    "Sleeping Dogs": "Suppress Outreach (Churn Risk)",
}


def build_customer_recommendations(
    df_customers: pd.DataFrame,
    budget: float = 15000.0,
    intervention_cost: float = 15.0,
    customer_ltv: float = 350.0,
    min_net_value: float = 0.0,
) -> pd.DataFrame:
    """
    Rank customers by expected net incremental value under budget and cost constraints.

    df_customers must include: customer_index, churn_probability, retention_uplift, segment.
    """
    df = df_customers.copy()
    max_targeted = max(0, int(np.floor(budget / max(intervention_cost, 1e-6))))

    df["expected_retention_benefit"] = df["retention_uplift"] * customer_ltv
    df["net_expected_value"] = df["expected_retention_benefit"] - intervention_cost

    # Only positive-uplift non-sleeping-dog customers are eligible for proactive targeting
    eligible = (df["net_expected_value"] > min_net_value) & (df["segment"] != "Sleeping Dogs")
    df = df.sort_values(by=["net_expected_value", "retention_uplift"], ascending=False).reset_index(drop=True)
    df["priority_rank"] = np.arange(1, len(df) + 1)

    eligible_sorted = (df["net_expected_value"] > min_net_value) & (df["segment"] != "Sleeping Dogs")
    eligible_indices = df.index[eligible_sorted].tolist()[:max_targeted]

    df["is_targeted"] = False
    df.loc[eligible_indices, "is_targeted"] = True

    def _action(row: pd.Series) -> str:
        if row["is_targeted"]:
            return "Target: Retention Call"
        if row["segment"] == "Persuadables":
            return "Hold: Outside Budget / Margin Cutoff"
        return RECOMMENDED_ACTIONS.get(str(row["segment"]), "No Intervention")

    df["recommended_action"] = df.apply(_action, axis=1)
    return df


def compare_targeting_policies(
    y_churn: np.ndarray,
    t: np.ndarray,
    propensity: np.ndarray,
    mu0_churn: np.ndarray,
    mu1_churn: np.ndarray,
    churn_prob: np.ndarray,
    retention_uplift: np.ndarray,
    budget: float = 15000.0,
    intervention_cost: float = 15.0,
    customer_ltv: float = 350.0,
    max_customers: int | None = None,
) -> dict[str, Any]:
    """
    Compare Causal Uplift targeting vs. Conventional Churn-Risk targeting vs. Random targeting
    under identical budget and cost assumptions, reporting both business simulation KPIs
    and Doubly Robust (AIPW) policy evaluation.
    """
    n = len(y_churn)
    budget_capacity = max(0, int(np.floor(budget / max(intervention_cost, 1e-6))))
    if max_customers is not None:
        budget_capacity = min(budget_capacity, int(max_customers))
    budget_capacity = min(budget_capacity, n)

    # 1. Causal Uplift policy (only treat positive net value up to capacity)
    net_vals = retention_uplift * customer_ltv - intervention_cost
    uplift_order = np.argsort(-retention_uplift, kind="mergesort")
    pi_causal = np.zeros(n, dtype=int)
    pos_candidates = [idx for idx in uplift_order if net_vals[idx] > 0][:budget_capacity]
    if len(pos_candidates) == 0 and budget_capacity > 0:
        pos_candidates = uplift_order[:budget_capacity].tolist()
    pi_causal[pos_candidates] = 1

    # 2. Conventional Churn-Risk policy (treat highest baseline churn probability up to capacity)
    churn_order = np.argsort(-churn_prob, kind="mergesort")
    pi_churn = np.zeros(n, dtype=int)
    if budget_capacity > 0:
        pi_churn[churn_order[:budget_capacity]] = 1

    # 3. Random policy (deterministic seed for reproducibility)
    rng = np.random.default_rng(42)
    rand_order = rng.permutation(n)
    pi_random = np.zeros(n, dtype=int)
    if budget_capacity > 0:
        pi_random[rand_order[:budget_capacity]] = 1

    policies = {
        "causal_uplift": pi_causal,
        "churn_risk": pi_churn,
        "random": pi_random,
    }

    results: dict[str, Any] = {}
    for name, pi in policies.items():
        targeted_n = int(pi.sum())
        total_cost = float(targeted_n * intervention_cost)
        # Simulated incremental retained customers from CATE sum (clearly labeled simulation)
        sim_inc_retained = float(np.sum(retention_uplift[pi == 1]))
        sim_rev_protected = float(sim_inc_retained * customer_ltv)
        sim_net_value = float(sim_rev_protected - total_cost)
        sim_roi_pct = float(((sim_rev_protected - total_cost) / total_cost) * 100.0) if total_cost > 0 else 0.0

        # Doubly Robust empirical evaluation on observed data
        dr_eval = compute_dr_policy_value(
            y_churn=y_churn,
            t=t,
            propensity=propensity,
            mu0_churn=mu0_churn,
            mu1_churn=mu1_churn,
            policy_treat=pi,
        )
        dr_inc_retained_vs_none = float(dr_eval["dr_gain_over_none"] * n)

        results[name] = {
            "strategy": name,
            "targeted_customers": targeted_n,
            "target_fraction": float(targeted_n / max(n, 1)),
            "campaign_cost": total_cost,
            "simulated_incremental_retained": sim_inc_retained,
            "simulated_revenue_protected": sim_rev_protected,
            "simulated_net_business_value": sim_net_value,
            "simulated_roi_percent": sim_roi_pct,
            "dr_policy_value": dr_eval["dr_policy_value"],
            "dr_gain_over_treat_none": dr_eval["dr_gain_over_none"],
            "dr_empirical_incremental_retained": dr_inc_retained_vs_none,
        }

    return {
        "population_size": n,
        "budget": float(budget),
        "intervention_cost": float(intervention_cost),
        "customer_ltv": float(customer_ltv),
        "max_affordable_customers": int(np.floor(budget / max(intervention_cost, 1e-6))),
        "simulation_disclaimer": (
            "Economic figures (LTV, intervention cost, ROI) are configurable business simulations layered on "
            "observed Orange Belgium retention-call treatment effects; the dataset evaluates a single binary call intervention."
        ),
        "policies": results,
    }
