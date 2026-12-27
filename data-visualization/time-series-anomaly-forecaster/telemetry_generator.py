"""
Synthetic Seasonal Telemetry Generator with Labeled Anomalies
Generates daily time-series traffic/resource metrics featuring trend,
weekly seasonality, Gaussian noise, and injected point anomalies.
"""

from typing import Tuple
import numpy as np
import pandas as pd


def generate_seasonal_telemetry(
    n_days: int = 140,
    period: int = 7,
    n_anomalies: int = 6,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Synthesize a daily time series with trend, sinusoidal seasonality, and anomalies.

    Args:
        n_days: Total number of daily observations.
        period: Seasonal cycle length in days (default 7 for weekly pattern).
        n_anomalies: Number of ground-truth point anomalies to inject.
        random_state: Seed for reproducibility.

    Returns:
        DataFrame with columns ['date', 't', 'value', 'true_trend', 'true_seasonal', 'is_anomaly'].
    """
    if n_days < period * 4:
        raise ValueError(f"n_days ({n_days}) must be at least 4 * period ({4 * period})")
    if n_anomalies < 0 or n_anomalies > n_days // 5:
        raise ValueError(f"n_anomalies must be in [0, {n_days // 5}], got {n_anomalies}")

    rng = np.random.RandomState(random_state)
    t = np.arange(n_days, dtype=np.float64)

    true_trend = 120.0 + 0.45 * t + 0.0012 * (t ** 2)
    true_seasonal = 22.0 * np.sin(2.0 * np.pi * t / period) + 8.0 * np.cos(4.0 * np.pi * t / period)
    noise = rng.normal(0.0, 4.5, size=n_days)

    values = true_trend + true_seasonal + noise
    is_anomaly = np.zeros(n_days, dtype=bool)

    if n_anomalies > 0:
        # Keep anomalies away from edges so decomposition & forecasting splits stay clean
        candidate_indices = np.arange(period * 2, n_days - period * 2)
        chosen = rng.choice(candidate_indices, size=n_anomalies, replace=False)
        for idx in chosen:
            sign = 1.0 if rng.rand() >= 0.35 else -1.0
            magnitude = float(rng.uniform(38.0, 58.0))
            values[idx] += sign * magnitude
            is_anomaly[idx] = True

    dates = pd.date_range(start="2026-07-01", periods=n_days, freq="D")
    return pd.DataFrame({
        "date": dates,
        "t": t.astype(int),
        "value": np.round(values, 2),
        "true_trend": np.round(true_trend, 2),
        "true_seasonal": np.round(true_seasonal, 2),
        "is_anomaly": is_anomaly,
    })


if __name__ == "__main__":
    df = generate_seasonal_telemetry(n_days=140, period=7, n_anomalies=6)
    print(f"Generated {len(df)} daily telemetry points from {df['date'].min().date()} to {df['date'].max().date()}.")
    print(f"Injected anomalies: {int(df['is_anomaly'].sum())}")
    print("\nInjected anomaly timestamps:")
    print(df[df["is_anomaly"]][["date", "t", "value", "true_trend"]].to_string(index=False))
