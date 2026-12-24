"""
End-to-End ML Diagnostics Runner
Trains candidate models, evaluates discrimination & calibration metrics,
prints a summary comparison table, and renders the diagnostic dashboard image.
"""

import os
from typing import Dict, Any

try:
    from .benchmark_models import create_classification_split, train_diagnostic_suite
    from .metrics import compute_classifier_diagnostics
    from .plotter import render_diagnostic_dashboard
except ImportError:
    from benchmark_models import create_classification_split, train_diagnostic_suite
    from metrics import compute_classifier_diagnostics
    from plotter import render_diagnostic_dashboard


def run_pipeline(output_image_path: str) -> Dict[str, Dict[str, Any]]:
    """Run full diagnostic benchmark and export visual dashboard."""
    X_train, X_test, y_train, y_test = create_classification_split(n_samples=2000, random_state=42)
    model_results = train_diagnostic_suite(X_train, y_train, X_test, random_state=42)

    diagnostics: Dict[str, Dict[str, Any]] = {}
    for name, res in model_results.items():
        diagnostics[name] = compute_classifier_diagnostics(
            y_true=y_test,
            y_proba=res["y_proba"],
            y_pred=res["y_pred"],
            n_bins=10,
        )

    render_diagnostic_dashboard(
        y_true=y_test,
        model_results=model_results,
        diagnostics=diagnostics,
        output_path=output_image_path,
    )
    return diagnostics


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    chart_path = os.path.join(base_dir, "outputs", "diagnostics_dashboard.png")

    report = run_pipeline(chart_path)
    print("=" * 72)
    print("        ML MODEL DISCRIMINATION & CALIBRATION DIAGNOSTIC SUMMARY")
    print("=" * 72)
    print(f"{'Model':<20s} {'ROC-AUC':>9s} {'PR-AUC':>9s} {'Brier':>9s} {'ECE':>9s} {'F1':>9s}")
    print("-" * 72)
    for model_name, m in report.items():
        print(
            f"{model_name:<20s} {m['roc_auc']:>9.4f} {m['pr_auc']:>9.4f} "
            f"{m['brier_score']:>9.4f} {m['ece']:>9.4f} {m['f1_score']:>9.4f}"
        )
    print("-" * 72)
    print(f"Saved 2x2 diagnostic plot to: {chart_path}")
