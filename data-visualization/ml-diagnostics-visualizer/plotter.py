"""
Headless Matplotlib Diagnostic Plotter
Generates a 2x2 diagnostic dashboard image comparing ROC curves,
Precision-Recall curves, reliability calibration diagrams, and ECE/Brier scores.
"""

import os
from typing import Dict, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

try:
    from .metrics import compute_calibration_bins
except ImportError:
    from metrics import compute_calibration_bins


PALETTE = {
    "LogisticRegression": "#2563eb",
    "RandomForest": "#059669",
    "GradientBoosting": "#d97706",
}


def render_diagnostic_dashboard(
    y_true: np.ndarray,
    model_results: Dict[str, Dict[str, Any]],
    diagnostics: Dict[str, Dict[str, Any]],
    output_path: str
) -> str:
    """
    Create and save a 4-panel ML diagnostics figure at output_path.
    """
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)
    fig.suptitle("Classification Discrimination & Probability Calibration Diagnostics", fontsize=14, fontweight="bold")

    ax_roc, ax_pr = axes[0, 0], axes[0, 1]
    ax_cal, ax_err = axes[1, 0], axes[1, 1]

    # 1. ROC Curves
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1, label="Random Baseline")
    for name, res in model_results.items():
        fpr, tpr, _ = roc_curve(y_true, res["y_proba"])
        auc_val = diagnostics[name]["roc_auc"]
        ax_roc.plot(fpr, tpr, color=PALETTE.get(name, "#334155"), linewidth=2, label=f"{name} (AUC={auc_val:.3f})")
    ax_roc.set_title("ROC Curve", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    # 2. Precision-Recall Curves
    baseline_pos = float(np.mean(y_true))
    ax_pr.axhline(baseline_pos, linestyle="--", color="#94a3b8", linewidth=1, label=f"Prevalence ({baseline_pos:.2f})")
    for name, res in model_results.items():
        prec, rec, _ = precision_recall_curve(y_true, res["y_proba"])
        pr_auc = diagnostics[name]["pr_auc"]
        ax_pr.plot(rec, prec, color=PALETTE.get(name, "#334155"), linewidth=2, label=f"{name} (AP={pr_auc:.3f})")
    ax_pr.set_title("Precision-Recall Curve", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(alpha=0.25)

    # 3. Calibration / Reliability Diagram
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1, label="Perfect Calibration")
    for name, res in model_results.items():
        confs, accs, _, ece = compute_calibration_bins(y_true, res["y_proba"], n_bins=10)
        ax_cal.plot(confs, accs, marker="o", color=PALETTE.get(name, "#334155"), linewidth=2, label=f"{name} (ECE={ece:.3f})")
    ax_cal.set_title("Reliability Diagram (Calibration)", fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Confidence")
    ax_cal.set_ylabel("Empirical Positive Fraction")
    ax_cal.legend(loc="upper left", fontsize=8)
    ax_cal.grid(alpha=0.25)

    # 4. Brier Score & ECE Comparison Bar Chart
    model_names = list(diagnostics.keys())
    x_pos = np.arange(len(model_names))
    width = 0.35
    brier_vals = [diagnostics[m]["brier_score"] for m in model_names]
    ece_vals = [diagnostics[m]["ece"] for m in model_names]

    ax_err.bar(x_pos - width / 2, brier_vals, width, label="Brier Score", color="#4f46e5")
    ax_err.bar(x_pos + width / 2, ece_vals, width, label="ECE", color="#f59e0b")
    ax_err.set_title("Calibration Error Comparison (Lower is Better)", fontweight="bold")
    ax_err.set_xticks(x_pos)
    ax_err.set_xticklabels(model_names, fontsize=9)
    ax_err.set_ylabel("Error")
    ax_err.legend(fontsize=8)
    ax_err.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
