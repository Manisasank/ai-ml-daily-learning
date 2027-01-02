"""
GBDT Convergence Benchmark & Outlier Robustness Visualization
Compares Single CART RegressionTree, Squared-Error GBDT, and Huber GBDT
across RMSE, MAE, R^2, and exports a stagewise test RMSE curve.
"""

import os
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .regression_data import generate_nonlinear_regression_data
    from .regression_tree import RegressionTree
    from .gbdt import GradientBoostingRegressor
except ImportError:
    from regression_data import generate_nonlinear_regression_data
    from regression_tree import RegressionTree
    from gbdt import GradientBoostingRegressor


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, and R^2 regression metrics."""
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_and_plot(output_image_path: str) -> Dict[str, Dict[str, float]]:
    """Run outlier robustness comparison and save stagewise RMSE plot."""
    X_tr, X_te, y_tr, y_te = generate_nonlinear_regression_data(
        n_samples=800, n_features=6, outlier_fraction=0.05, random_state=42
    )

    single_tree = RegressionTree(max_depth=5, min_samples_split=4).fit(X_tr, y_tr)
    gb_mse = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, loss="squared_error", subsample=0.85, random_state=42
    ).fit(X_tr, y_tr)
    gb_hub = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, loss="huber", huber_alpha=0.85, subsample=0.85, random_state=42
    ).fit(X_tr, y_tr)

    tree_metrics = compute_metrics(y_te, single_tree.predict(X_te))
    mse_metrics = compute_metrics(y_te, gb_mse.predict(X_te))
    hub_metrics = compute_metrics(y_te, gb_hub.predict(X_te))

    # Stagewise test RMSE trajectories
    mse_stage_rmse: List[float] = [
        float(np.sqrt(mean_squared_error(y_te, pred))) for pred in gb_mse.staged_predict(X_te)
    ]
    hub_stage_rmse: List[float] = [
        float(np.sqrt(mean_squared_error(y_te, pred))) for pred in gb_hub.staged_predict(X_te)
    ]

    out_dir = os.path.dirname(os.path.abspath(output_image_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    stages = np.arange(1, len(mse_stage_rmse) + 1)
    ax.axhline(tree_metrics["rmse"], linestyle=":", color="#64748b", linewidth=1.8, label=f"Single CART Tree (RMSE={tree_metrics['rmse']:.2f})")
    ax.plot(stages, mse_stage_rmse, color="#dc2626", linewidth=2.0, label=f"GBDT Squared Loss (Final={mse_metrics['rmse']:.2f})")
    ax.plot(stages, hub_stage_rmse, color="#059669", linewidth=2.2, label=f"GBDT Huber Loss (Final={hub_metrics['rmse']:.2f})")

    ax.set_title("Stagewise Test RMSE under 5% Heavy-Tailed Training Outliers", fontsize=12, fontweight="bold")
    ax.set_xlabel("Boosting Stage (Number of Trees)")
    ax.set_ylabel("Out-of-Sample Test RMSE")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_image_path)
    plt.close(fig)

    return {
        "Single CART Tree (depth=5)": tree_metrics,
        "GBDT (Squared Error)": mse_metrics,
        "GBDT (Huber Loss)": hub_metrics,
    }


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    chart_path = os.path.join(base_dir, "outputs", "gbdt_convergence.png")
    summary = evaluate_and_plot(chart_path)

    print("=" * 64)
    print("       GRADIENT BOOSTING OUTLIER ROBUSTNESS BENCHMARK")
    print("=" * 64)
    print(f"{'Model':<28s} {'Test RMSE':>11s} {'Test MAE':>11s} {'Test R^2':>11s}")
    print("-" * 64)
    for name, m in summary.items():
        print(f"{name:<28s} {m['rmse']:>11.4f} {m['mae']:>11.4f} {m['r2']:>11.4f}")
    print("-" * 64)
    print(f"Stagewise curve saved to: {chart_path}")
