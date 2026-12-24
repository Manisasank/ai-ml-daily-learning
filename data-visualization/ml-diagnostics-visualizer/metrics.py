"""
Probability Calibration & Discrimination Metrics
Implements Expected Calibration Error (ECE), reliability binning,
Brier score, ROC-AUC, PR-AUC, and confusion matrix statistics.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_calibration_bins(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Partition predicted probabilities into uniform bins to measure calibration.

    Returns:
        mean_confidences: Mean predicted probability per non-empty bin.
        empirical_accuracies: True positive fraction per non-empty bin.
        bin_counts: Sample count per non-empty bin.
        ece: Expected Calibration Error in [0, 1].
    """
    if n_bins <= 1:
        raise ValueError(f"n_bins must be > 1, got {n_bins}")

    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_proba, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_proba {y_p.shape}")
    if np.any(y_p < 0.0) or np.any(y_p > 1.0):
        raise ValueError("y_proba values must lie within [0.0, 1.0]")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_confs, emp_accs, counts = [], [], []
    total_samples = len(y_t)
    ece = 0.0

    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)

        count = int(np.sum(mask))
        if count == 0:
            continue

        avg_conf = float(np.mean(y_p[mask]))
        avg_acc = float(np.mean(y_t[mask]))
        ece += (count / total_samples) * abs(avg_acc - avg_conf)

        mean_confs.append(avg_conf)
        emp_accs.append(avg_acc)
        counts.append(count)

    return (
        np.array(mean_confs, dtype=np.float64),
        np.array(emp_accs, dtype=np.float64),
        np.array(counts, dtype=int),
        float(ece),
    )


def compute_classifier_diagnostics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10
) -> Dict[str, Any]:
    """
    Compute discrimination, calibration, and thresholded metrics for a classifier.
    """
    _, _, _, ece = compute_calibration_bins(y_true, y_proba, n_bins=n_bins)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "ece": round(ece, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


if __name__ == "__main__":
    rng = np.random.RandomState(42)
    y_true_sample = rng.randint(0, 2, size=500)
    # Well-calibrated probs vs overconfident probs
    y_prob_good = np.where(y_true_sample == 1, rng.uniform(0.55, 0.90, 500), rng.uniform(0.10, 0.45, 500))
    y_pred_good = (y_prob_good >= 0.5).astype(int)

    metrics = compute_classifier_diagnostics(y_true_sample, y_prob_good, y_pred_good)
    print("Diagnostic metrics self-check:")
    for k, v in metrics.items():
        print(f"  {k:<18s}: {v}")
