# Time-Series Seasonal Decomposition, Anomaly Detection & Holt-Winters Forecaster

An end-to-end pure-Python/NumPy/Matplotlib time-series analysis pipeline combining **Classical Additive Seasonal Decomposition**, **Median Absolute Deviation (MAD) Anomaly Detection**, and **Triple Exponential Smoothing (Holt-Winters)** forecasting.

---

## 📌 Project Overview

Real-world telemetry streams exhibit upward/downward trends, repeating weekly seasonality, sensor noise, and sudden outlier spikes. Standard Z-score anomaly detectors suffer from variance masking when spikes inflate sample mean/std, and forecasting models degrade unless anomalies are despiked prior to parameter smoothing. This project implements:

1. **Seasonal Telemetry Synthesizer (`telemetry_generator.py`):** Generates 140 days of daily metrics with quadratic trend, weekly seasonality (`period=7`), Gaussian noise, and 6 labeled point anomalies.
2. **Additive Decomposer (`decomposer.py`):** Separates $Y_t = T_t + S_t + R_t$ using boundary-extrapolated centered moving averages and anomaly-robust phase-wise medians.
3. **MAD Anomaly Detector & Holt-Winters Forecaster (`forecaster_detector.py`):** Detects point spikes via Modified Z-Score (`|Z| >= 3.5`), despikes the series, and trains Holt-Winters triple exponential smoothing from scratch.
4. **Visualization Dashboard & Unit Tests (`run_timeseries_pipeline.py`, `test_timeseries.py`):** Generates a 3-panel high-DPI PNG plot (`outputs/timeseries_diagnostics.png`) and verifies precision/recall/F1 and forecast accuracy.

---

## 📊 Rendered Diagnostic Dashboard

![Time-Series Diagnostics Dashboard](outputs/timeseries_diagnostics.png)

### Observed Benchmark Results (140 Days, 14-Day Out-of-Sample Horizon)

| Task / Model | Precision | Recall | F1-Score | 14-Day RMSE (↓) | 14-Day MAE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MAD Residual Detector** (`z >= 3.5`) | **1.0000** | **1.0000** | **1.0000** | — | — |
| **Seasonal Naive Baseline** (`m=7`) | — | — | — | 9.244 | 7.145 |
| **Holt-Winters Additive** (`alpha=0.25, beta=0.08, gamma=0.25`) | — | — | — | **7.975** | **6.831** |

---

## 📐 Mathematical Formulations

### 1. Additive Seasonal Decomposition & Robust Z-Score
$$Y_t = T_t + S_t + R_t$$
$$\operatorname{MAD} = \operatorname{median}(|R_t - \tilde{R}|), \quad Z_t = \frac{R_t - \tilde{R}}{1.4826 \cdot \operatorname{MAD}}$$

### 2. Holt-Winters Additive Smoothing Updates
$$\ell_t = \alpha (y_t - s_{t-m}) + (1 - \alpha)(\ell_{t-1} + b_{t-1})$$
$$b_t = \beta (\ell_t - \ell_{t-1}) + (1 - \beta) b_{t-1}$$
$$s_t = \gamma (y_t - \ell_t) + (1 - \gamma) s_{t-m}$$
$$\hat{y}_{t+h} = \ell_t + h \cdot b_t + s_{t - m + ((h - 1) \bmod m)}$$

---

## 🚀 Quickstart & Usage

### 1. Generate Benchmark Report & 3-Panel Dashboard Plot
```bash
python data-visualization/time-series-anomaly-forecaster/run_timeseries_pipeline.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s data-visualization/time-series-anomaly-forecaster -t data-visualization/time-series-anomaly-forecaster -v
```
