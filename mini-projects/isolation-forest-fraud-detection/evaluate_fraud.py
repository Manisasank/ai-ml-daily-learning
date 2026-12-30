"""
Fraud Anomaly Detection Evaluation Benchmark & CLI
Compares Pure-NumPy Isolation Forest against an Unsupervised Euclidean Z-Score
baseline on ROC-AUC, PR-AUC, Precision, Recall, and F1-score.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from .transaction_generator import FEATURE_NAMES, generate_transaction_dataset
    from .isolation_forest import IsolationForest
except ImportError:
    from transaction_generator import FEATURE_NAMES, generate_transaction_dataset
    from isolation_forest import IsolationForest


def zscore_distance_baseline(X: np.ndarray, contamination: float) -> tuple:
    """Unsupervised L2 distance-from-mean baseline for comparison."""
    scaled = StandardScaler().fit_transform(X)
    dists = np.linalg.norm(scaled, axis=1)
    norm_scores = dists / (np.max(dists) + 1e-9)
    thresh = float(np.quantile(norm_scores, 1.0 - contamination))
    preds = (norm_scores >= thresh).astype(int)
    return norm_scores, preds


def compute_fraud_metrics(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict:
    """Compute ROC-AUC, PR-AUC, Precision, Recall, and F1-Score."""
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


if __name__ == "__main__":
    X, y, feats = generate_transaction_dataset(n_normal=1200, n_fraud=45, random_state=42)
    contamination = float(np.mean(y))

    # 1. Pure-NumPy Isolation Forest
    iforest = IsolationForest(
        n_estimators=120,
        max_samples=256,
        contamination=contamination,
        random_state=42,
    ).fit(X)
    if_scores = iforest.anomaly_score(X)
    if_preds = iforest.predict(X)
    if_metrics = compute_fraud_metrics(y, if_scores, if_preds)

    # 2. Euclidean Z-Score Baseline
    z_scores, z_preds = zscore_distance_baseline(X, contamination=contamination)
    z_metrics = compute_fraud_metrics(y, z_scores, z_preds)

    print("=" * 68)
    print("       UNSUPERVISED FRAUD ANOMALY DETECTION BENCHMARK (N=1245)")
    print("=" * 68)
    print(f"{'Model':<26s} {'ROC-AUC':>9s} {'PR-AUC':>9s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s}")
    print("-" * 68)
    for label, m in [("Euclidean Z-Score", z_metrics), ("Isolation Forest (Ours)", if_metrics)]:
        print(
            f"{label:<26s} {m['roc_auc']:>9.4f} {m['pr_auc']:>9.4f} "
            f"{m['precision']:>7.4f} {m['recall']:>7.4f} {m['f1']:>7.4f}"
        )

    print("\n--- Isolation Forest Classification Report ---")
    print(classification_report(y, if_preds, target_names=["Legitimate", "Fraud"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y, if_preds))

    top_idx = int(np.argmax(if_scores))
    print(f"\nHighest Risk Transaction (#{top_idx}, score={if_scores[top_idx]:.4f}, true_fraud={bool(y[top_idx])}):")
    for fname, val in zip(FEATURE_NAMES, X[top_idx]):
        print(f"  {fname:<24s}: {val:.2f}")
