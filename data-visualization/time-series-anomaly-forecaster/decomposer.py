"""
Classical Additive Time-Series Decomposition Engine
Separates observed telemetry into Trend, Seasonal, and Residual components
using edge-extrapolated centered smoothing and anomaly-robust phase medians.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DecompositionResult:
    """Immutable container for additive time-series components."""
    observed: np.ndarray
    trend: np.ndarray
    seasonal: np.ndarray
    residual: np.ndarray
    period: int


def _estimate_trend(values: np.ndarray, period: int) -> np.ndarray:
    """
    Estimate smooth trend using centered moving average with linear edge extrapolation
    so boundary values are defined without NaNs.
    """
    n = len(values)
    series = pd.Series(values, dtype=np.float64)
    # Centered rolling mean for interior
    ma = series.rolling(window=period, center=True).mean()

    # For even periods, apply 2x2 centering pass
    if period % 2 == 0:
        ma = ma.rolling(window=2, center=True).mean()

    trend = ma.to_numpy(copy=True)
    valid_idx = np.where(~np.isnan(trend))[0]
    if len(valid_idx) < 2:
        return np.full(n, float(np.mean(values)), dtype=np.float64)

    first_valid, last_valid = int(valid_idx[0]), int(valid_idx[-1])

    # Linear extrapolate start boundary using first valid slope segment
    start_span = min(period, len(valid_idx))
    start_slope = (trend[valid_idx[start_span - 1]] - trend[first_valid]) / max(start_span - 1, 1)
    for i in range(first_valid):
        trend[i] = trend[first_valid] - start_slope * (first_valid - i)

    # Linear extrapolate end boundary using last valid slope segment
    end_slope = (trend[last_valid] - trend[valid_idx[-start_span]]) / max(start_span - 1, 1)
    for i in range(last_valid + 1, n):
        trend[i] = trend[last_valid] + end_slope * (i - last_valid)

    return trend


def decompose_additive(values: np.ndarray, period: int = 7) -> DecompositionResult:
    """
    Perform robust additive decomposition: Y_t = Trend_t + Seasonal_t + Residual_t.

    Uses phase-wise medians across cycles to prevent point anomalies from
    distorting the seasonal profile.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < period * 2:
        raise ValueError(f"Expected 1D series of length >= {2 * period}, got shape {arr.shape}")
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    trend = _estimate_trend(arr, period=period)
    detrended = arr - trend

    # Robust phase seasonal estimate via median across repeating cycles
    seasonal_pattern = np.zeros(period, dtype=np.float64)
    for phase in range(period):
        seasonal_pattern[phase] = float(np.median(detrended[phase::period]))

    # Zero-center seasonal profile
    seasonal_pattern -= np.mean(seasonal_pattern)
    seasonal = np.array([seasonal_pattern[i % period] for i in range(len(arr))], dtype=np.float64)

    residual = arr - trend - seasonal
    return DecompositionResult(
        observed=arr,
        trend=trend,
        seasonal=seasonal,
        residual=residual,
        period=period,
    )


if __name__ == "__main__":
    from telemetry_generator import generate_seasonal_telemetry

    df = generate_seasonal_telemetry(n_days=140, period=7, n_anomalies=6)
    res = decompose_additive(df["value"].to_numpy(), period=7)

    recon_err = float(np.max(np.abs((res.trend + res.seasonal + res.residual) - res.observed)))
    trend_mae = float(np.mean(np.abs(res.trend - df["true_trend"].to_numpy())))
    seasonal_mae = float(np.mean(np.abs(res.seasonal - df["true_seasonal"].to_numpy())))

    print(f"Additive reconstruction max error: {recon_err:.2e}")
    print(f"Recovered trend MAE              : {trend_mae:.3f}")
    print(f"Recovered seasonal MAE           : {seasonal_mae:.3f}")
    print(f"Residual std deviation           : {np.std(res.residual):.3f}")
