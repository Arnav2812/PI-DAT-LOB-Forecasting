import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, cohen_kappa_score


def calculate_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Computes standard financial forecasting classification metrics.

    Classes: 0=Down, 1=Stationary, 2=Up.
    """
    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision": precision,
        "recall": recall,
        "cohen_kappa": kappa,
    }


def calculate_microstructural_violation_rate(
    y_pred: np.ndarray,
    ofi: np.ndarray,
    ask_vol_1: np.ndarray,
    bid_vol_1: np.ndarray,
    wall_ratio_threshold: float = 1.5,
) -> dict[str, float]:
    """Computes the domain-specific Microstructural Violation Rate (MVR).

    Measures the percentage of test predictions that violate physical liquidity constraints:
      1. Upward Violation: Predicting UP (2) against an Ask Wall (Ask Vol / Bid Vol > threshold)
         while net order flow is selling (OFI < 0).
      2. Downward Violation: Predicting DOWN (0) against a Bid Wall (Bid Vol / Ask Vol > threshold)
         while net order flow is buying (OFI > 0).

    Returns:
    --------
    dict containing:
      - mvr_total: Total % of test predictions violating physical liquidity rules.
      - mvr_up: % of Ask Wall violations.
      - mvr_down: % of Bid Wall violations.
      - total_wall_events: Total instances where a significant queue wall existed.
    """
    eps = 1e-5
    n_samples = len(y_pred)
    assert n_samples == len(ofi) == len(ask_vol_1) == len(bid_vol_1)

    # Detect physical walls
    ask_wall_mask = (ask_vol_1 / (bid_vol_1 + eps)) >= wall_ratio_threshold
    bid_wall_mask = (bid_vol_1 / (ask_vol_1 + eps)) >= wall_ratio_threshold

    # Violation conditions
    up_violations = (y_pred == 2) & ask_wall_mask & (ofi < 0)
    down_violations = (y_pred == 0) & bid_wall_mask & (ofi > 0)

    total_violations = np.sum(up_violations) + np.sum(down_violations)
    total_walls = np.sum(ask_wall_mask | bid_wall_mask)

    mvr_total = float((total_violations / max(1, n_samples)) * 100.0)
    mvr_up = float((np.sum(up_violations) / max(1, n_samples)) * 100.0)
    mvr_down = float((np.sum(down_violations) / max(1, n_samples)) * 100.0)

    return {
        "mvr_total_pct": mvr_total,
        "mvr_up_pct": mvr_up,
        "mvr_down_pct": mvr_down,
        "total_wall_events": int(total_walls),
        "total_violations": int(total_violations),
    }