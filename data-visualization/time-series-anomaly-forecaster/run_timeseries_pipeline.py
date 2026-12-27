"""
Time-Series Decomposition, Anomaly Detection & Forecasting Dashboard
Evaluates anomaly Precision/Recall/F1, compares Holt-Winters vs Seasonal Naive
14-day forecasts, and renders a 3-panel diagnostic PNG figure.
"""

import os
from typing import Dict, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .telemetry_generator import generate_seasonal_telemetry
    from .decomposer import decompose_additive
    from .forecaster_detector import HoltWintersForecaster, detect_residual_anomalies
except ImportError:
    from telemetry_generator import generate_seasonal_telemetry
    from decomposer import decompose_additive
    from forecaster_detector import HoltWintersForecaster, detect_residual_anomalies


def run_timeseries_diagnostics(
    output_image_path: str,
    horizon: int = 14,
    z_threshold: float = 3.5,
) -> Dict[str, Any]:
    """Execute decomposition, anomaly detection, forecast benchmark, and chart export."""
    df = generate_seasonal_telemetry(n_days=140, period=7, n_anomalies=6, random_state=42)
    raw_vals = df["value"].to_numpy()
    dates = df["date"]

    decomp = decompose_additive(raw_vals, period=7)
    flags, robust_z = detect_residual_anomalies(decomp.residual, z_threshold=z_threshold)

    # Anomaly detection metrics
    truth = df["is_anomaly"].to_numpy()
    tp = int(np.sum(flags & truth))
    fp = int(np.sum(flags & ~truth))
    fn = int(np.sum(~flags & truth))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Replace detected anomalies before forecasting so spikes do not skew smoothing state
    despiked = np.where(flags, decomp.trend + decomp.seasonal, raw_vals)
    train_y = despiked[:-horizon]
    test_y = raw_vals[-horizon:]

    # 1. Holt-Winters forecast
    hw = HoltWintersForecaster(period=7, alpha=0.25, beta=0.08, gamma=0.25).fit(train_y)
    hw_pred = hw.predict(horizon=horizon)
    hw_rmse = float(np.sqrt(np.mean((test_y - hw_pred) ** 2)))
    hw_mae = float(np.mean(np.abs(test_y - hw_pred)))

    # 2. Seasonal Naive baseline (repeat previous 7-day cycle)
    naive_pred = np.array([train_y[-7 + (i % 7)] for i in range(horizon)], dtype=np.float64)
    naive_rmse = float(np.sqrt(np.mean((test_y - naive_pred) ** 2)))
    naive_mae = float(np.mean(np.abs(test_y - naive_pred)))

    # Render 3-panel visualization
    out_dir = os.path.dirname(os.path.abspath(output_image_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), dpi=150, sharex=True)
    fig.suptitle("Seasonal Telemetry: Decomposition, MAD Anomalies & 14-Day Forecast", fontsize=13, fontweight="bold")

    # Panel 1: Observed, Detected Anomalies, Forecast
    ax1 = axes[0]
    ax1.plot(dates, raw_vals, color="#334155", linewidth=1.4, label="Observed Telemetry")
    ax1.scatter(dates[flags], raw_vals[flags], color="#dc2626", s=55, zorder=5, label=f"Detected Anomalies (n={int(np.sum(flags))})")
    ax1.plot(dates[-horizon:], hw_pred, color="#2563eb", linewidth=2.2, linestyle="--", label=f"Holt-Winters Forecast (RMSE={hw_rmse:.2f})")
    ax1.plot(dates[-horizon:], naive_pred, color="#94a3b8", linewidth=1.5, linestyle=":", label=f"Seasonal Naive (RMSE={naive_rmse:.2f})")
    ax1.set_title("Observed Series, Detected Anomalies & Out-of-Sample Forecast", fontweight="bold")
    ax1.set_ylabel("Traffic")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.25)

    # Panel 2: Trend & Seasonal Component
    ax2 = axes[1]
    ax2.plot(dates, decomp.trend, color="#059669", linewidth=2.0, label="Extracted Trend")
    ax2.plot(dates, decomp.trend + decomp.seasonal, color="#10b981", alpha=0.45, linewidth=1.2, label="Trend + Seasonal")
    ax2.set_title("Extracted Trend & Weekly Seasonal Reconstruction", fontweight="bold")
    ax2.set_ylabel("Level")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.25)

    # Panel 3: Modified Z-Score Residual Control Chart
    ax3 = axes[2]
    ax3.plot(dates, robust_z, color="#6366f1", linewidth=1.2, label="Residual Modified Z-Score (MAD)")
    ax3.axhline(z_threshold, color="#dc2626", linestyle="--", linewidth=1.0, label=f"Threshold (+/-{z_threshold})")
    ax3.axhline(-z_threshold, color="#dc2626", linestyle="--", linewidth=1.0)
    ax3.scatter(dates[flags], robust_z[flags], color="#dc2626", s=45, zorder=5)
    ax3.set_title("Residual Anomaly Score Control Chart", fontweight="bold")
    ax3.set_ylabel("Robust Z")
    ax3.set_xlabel("Date")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(output_image_path)
    plt.close(fig)

    return {
        "anomaly_precision": round(precision, 4),
        "anomaly_recall": round(recall, 4),
        "anomaly_f1": round(f1, 4),
        "hw_rmse": round(hw_rmse, 4),
        "hw_mae": round(hw_mae, 4),
        "naive_rmse": round(naive_rmse, 4),
        "naive_mae": round(naive_mae, 4),
    }


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(base_dir, "outputs", "timeseries_diagnostics.png")
    metrics = run_timeseries_diagnostics(img_path)

    print("=" * 64)
    print("        TIME-SERIES ANOMALY & FORECAST BENCHMARK REPORT")
    print("=" * 64)
    print(f"Anomaly Precision : {metrics['anomaly_precision']:.4f}")
    print(f"Anomaly Recall    : {metrics['anomaly_recall']:.4f}")
    print(f"Anomaly F1-Score  : {metrics['anomaly_f1']:.4f}")
    print("-" * 64)
    print(f"Seasonal Naive 14-Day Forecast -> RMSE: {metrics['naive_rmse']:.3f} | MAE: {metrics['naive_mae']:.3f}")
    print(f"Holt-Winters 14-Day Forecast   -> RMSE: {metrics['hw_rmse']:.3f} | MAE: {metrics['hw_mae']:.3f}")
    print(f"Chart saved to: {img_path}")
