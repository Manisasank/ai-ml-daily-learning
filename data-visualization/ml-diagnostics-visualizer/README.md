# ML Model Discrimination & Probability Calibration Visualizer

A quantitative diagnostics and visualization toolkit built with `matplotlib`, `numpy`, and `scikit-learn` to evaluate **classification discrimination** (ROC-AUC, PR-AUC) alongside **probability calibration** (Brier Score, Expected Calibration Error, Reliability Diagrams).

---

## 📌 Project Overview

High classification accuracy or ROC-AUC alone does not guarantee that predicted probabilities reflect true event likelihoods. Tree ensembles like Random Forests often exhibit sigmoidal calibration bias (high confidence error) even when ranking accuracy is strong. This project benchmarks and visualizes:

1. **Multi-Model Training Suite (`benchmark_models.py`):** Trains Logistic Regression, Random Forest, and Gradient Boosting classifiers on an imbalanced (`72% / 28%`) synthetic dataset with standardized features.
2. **Calibration & Error Metrics (`metrics.py`):** Computes uniform-bin reliability curves, **Expected Calibration Error (ECE)**, **Brier Score**, **ROC-AUC**, **PR-AUC**, and **F1-Score**.
3. **Headless Multi-Panel Dashboard (`plotter.py`):** Renders a 2×2 high-DPI figure (`outputs/diagnostics_dashboard.png`) comparing ROC curves, Precision-Recall curves, Reliability diagrams, and Brier/ECE error bars.
4. **Automated Verification (`test_visualizer.py`):** Validates calibration bin partitioning, ECE bounds, input checks, and end-to-end chart export.

---

## 📊 Rendered Diagnostic Dashboard

![ML Diagnostics Dashboard](outputs/diagnostics_dashboard.png)

### Observed Benchmark Results ($N=2000$, 25% Stratified Test Split)

| Model | ROC-AUC | PR-AUC | Brier Score (↓) | ECE (↓) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7519 | 0.6023 | 0.1671 | **0.0450** | 0.4867 |
| **Random Forest** (`n=120`) | **0.8804** | **0.7896** | 0.1270 | 0.0939 | 0.6496 |
| **Gradient Boosting** (`n=100`) | 0.8785 | 0.7886 | **0.1211** | 0.0505 | **0.6825** |

*Key insight: While Random Forest edges ahead slightly on ROC-AUC (`0.8804`), Gradient Boosting delivers better probability calibration (ECE `0.0505` vs `0.0939`), lower Brier loss (`0.1211`), and higher F1 (`0.6825`).*

---

## 📐 Mathematical Formulations

### 1. Expected Calibration Error (ECE)
Partition predictions into $M$ equal-width bins $B_m$:
$$\operatorname{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \operatorname{acc}(B_m) - \operatorname{conf}(B_m) \right|$$

### 2. Brier Score
Mean squared error between predicted probabilities $\hat{p}_i$ and binary outcomes $y_i \in \{0, 1\}$:
$$\operatorname{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$

---

## 🚀 Quickstart & Usage

### 1. Generate Diagnostic Summary & Dashboard Chart
```bash
python data-visualization/ml-diagnostics-visualizer/run_diagnostics.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s data-visualization/ml-diagnostics-visualizer -t data-visualization/ml-diagnostics-visualizer -v
```
