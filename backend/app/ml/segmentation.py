"""Four-quadrant causal customer segmentation using CATE, uncertainty, and baseline churn risk."""

from typing import Literal
import numpy as np
from scipy.stats import norm

SegmentName = Literal["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]


def classify_customer_segment(
    retention_uplift: float,
    baseline_churn_prob: float,
    std_error: float = 0.01,
    uplift_pos_threshold: float = 0.005,
    uplift_neg_threshold: float = 0.005,
    high_risk_threshold: float = 0.05,
) -> dict:
    """
    Segment an individual customer into one of the four uplift quadrants.

    Uses estimated treatment effect (retention_uplift = -tau_churn), uncertainty,
    and baseline control churn risk—never baseline churn risk alone.
    """
    se = max(float(std_error), 1e-5)
    z_stat = float(retention_uplift / se)
    prob_positive = float(norm.cdf(z_stat))

    if retention_uplift >= uplift_pos_threshold:
        segment: SegmentName = "Persuadables"
    elif retention_uplift <= -uplift_neg_threshold:
        segment = "Sleeping Dogs"
    elif baseline_churn_prob >= high_risk_threshold:
        segment = "Lost Causes"
    else:
        segment = "Sure Things"

    return {
        "segment": segment,
        "z_score": z_stat,
        "prob_positive_uplift": prob_positive,
        "responsiveness_score": float(np.clip(prob_positive * 100.0, 0.0, 100.0)),
    }


def segment_population(
    retention_uplifts: np.ndarray,
    baseline_churn_probs: np.ndarray,
    std_errors: np.ndarray,
    uplift_pos_threshold: float = 0.005,
    uplift_neg_threshold: float = 0.005,
    high_risk_threshold: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 4-quadrant segmentation across a population."""
    u = np.asarray(retention_uplifts, dtype=np.float64)
    p0 = np.asarray(baseline_churn_probs, dtype=np.float64)
    se = np.maximum(np.asarray(std_errors, dtype=np.float64), 1e-5)

    prob_pos = norm.cdf(u / se)
    responsiveness = np.clip(prob_pos * 100.0, 0.0, 100.0)

    segments = np.empty(len(u), dtype=object)
    persuadable = u >= uplift_pos_threshold
    sleeping = u <= -uplift_neg_threshold
    neutral = (~persuadable) & (~sleeping)
    lost = neutral & (p0 >= high_risk_threshold)
    sure = neutral & (~lost)

    segments[persuadable] = "Persuadables"
    segments[sleeping] = "Sleeping Dogs"
    segments[lost] = "Lost Causes"
    segments[sure] = "Sure Things"

    return segments, prob_pos, responsiveness
