"""
Holt-Winters Exponential Smoothing Forecaster & Robust Anomaly Detector
Implements triple exponential smoothing (level, trend, additive seasonality)
alongside Median Absolute Deviation (MAD) residual anomaly scoring.
"""

from typing import Tuple
import numpy as np


class HoltWintersForecaster:
    """Additive Holt-Winters Triple Exponential Smoothing forecaster."""

    def __init__(
        self,
        period: int = 7,
        alpha: float = 0.25,
        beta: float = 0.08,
        gamma: float = 0.25,
    ) -> None:
        if period < 2:
            raise ValueError(f"period must be >= 2, got {period}")
        for name, val in [("alpha", alpha), ("beta", beta), ("gamma", gamma)]:
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")

        self.period = period
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.level_: float = 0.0
        self.trend_: float = 0.0
        self.seasonals_: np.ndarray = np.array([])
        self.fitted_values_: np.ndarray = np.array([])

    def fit(self, train_series: np.ndarray) -> "HoltWintersForecaster":
        """Fit level, trend, and seasonal states across training observations."""
        y = np.asarray(train_series, dtype=np.float64)
        if y.ndim != 1 or len(y) < self.period * 2:
            raise ValueError(f"Need at least 2*period ({2 * self.period}) observations, got {len(y)}")

        m = self.period
        # Initialize level and trend from first two complete cycles
        init_level = float(np.mean(y[:m]))
        cycle_1_mean = float(np.mean(y[:m]))
        cycle_2_mean = float(np.mean(y[m:2 * m]))
        init_trend = (cycle_2_mean - cycle_1_mean) / m

        # Initialize seasonal components from first cycle deviations
        seasonals = list(y[:m] - init_level)

        level = init_level
        trend = init_trend
        fitted = []

        for t in range(len(y)):
            seasonal_prev = seasonals[t]
            forecast_t = level + trend + seasonal_prev
            fitted.append(forecast_t)

            new_level = self.alpha * (y[t] - seasonal_prev) + (1.0 - self.alpha) * (level + trend)
            new_trend = self.beta * (new_level - level) + (1.0 - self.beta) * trend
            new_seasonal = self.gamma * (y[t] - new_level) + (1.0 - self.gamma) * seasonal_prev

            level = new_level
            trend = new_trend
            seasonals.append(new_seasonal)

        self.level_ = level
        self.trend_ = trend
        self.seasonals_ = np.array(seasonals[-m:], dtype=np.float64)
        self.fitted_values_ = np.array(fitted, dtype=np.float64)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        """Forecast next `horizon` steps out of sample."""
        if self.seasonals_.size == 0:
            raise ValueError("HoltWintersForecaster must be fitted before predict()")
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")

        preds = [
            self.level_ + h * self.trend_ + self.seasonals_[(h - 1) % self.period]
            for h in range(1, horizon + 1)
        ]
        return np.array(preds, dtype=np.float64)


def detect_residual_anomalies(
    residuals: np.ndarray,
    z_threshold: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identify point anomalies using Modified Z-Score based on Median Absolute Deviation (MAD).

    Args:
        residuals: Residual component array from time-series decomposition.
        z_threshold: Cutoff on absolute robust Z-score.

    Returns:
        flags: Boolean mask where True indicates detected anomaly.
        robust_z: Modified Z-score array.
    """
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be positive, got {z_threshold}")

    r = np.asarray(residuals, dtype=np.float64)
    median_r = float(np.median(r))
    mad = float(np.median(np.abs(r - median_r)))
    # 1.4826 scales MAD to match standard deviation for normal distributions
    sigma_est = 1.4826 * mad

    if sigma_est < 1e-9:
        robust_z = np.zeros_like(r)
    else:
        robust_z = (r - median_r) / sigma_est

    flags = np.abs(robust_z) >= z_threshold
    return flags, robust_z


if __name__ == "__main__":
    from telemetry_generator import generate_seasonal_telemetry
    from decomposer import decompose_additive

    df = generate_seasonal_telemetry(n_days=140, period=7, n_anomalies=6)
    decomp = decompose_additive(df["value"].to_numpy(), period=7)

    flags, z_scores = detect_residual_anomalies(decomp.residual, z_threshold=3.5)
    tp = int(np.sum(flags & df["is_anomaly"].to_numpy()))
    fp = int(np.sum(flags & ~df["is_anomaly"].to_numpy()))
    fn = int(np.sum(~flags & df["is_anomaly"].to_numpy()))
    print(f"MAD Anomaly Detection -> TP={tp}, FP={fp}, FN={fn}")

    # Test 14-day forecast using first 126 cleaned days
    cleaned = np.where(flags, decomp.trend + decomp.seasonal, df["value"].to_numpy())
    train_y, test_y = cleaned[:-14], df["value"].to_numpy()[-14:]
    hw = HoltWintersForecaster(period=7, alpha=0.25, beta=0.08, gamma=0.25).fit(train_y)
    forecast = hw.predict(horizon=14)
    rmse = float(np.sqrt(np.mean((test_y - forecast) ** 2)))
    print(f"14-Day Out-of-Sample Holt-Winters RMSE: {rmse:.3f}")
