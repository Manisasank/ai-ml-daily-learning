# Isolation Forest Fraud & Anomaly Detection (From Scratch in NumPy)

A pure-Python/NumPy implementation of Liu, Ting, and Zhou's **Isolation Forest (`iForest`)** algorithm for unsupervised credit card fraud detection — featuring randomized axis-aligned binary space partitioning (`IsolationTree`), BST path-length normalization $c(\psi)$, contamination thresholding, and ROC-AUC / PR-AUC benchmarking.

---

## 📌 Project Overview

Unlike density or distance-based anomaly detectors that build profiles of normal points, **Isolation Forest** isolates anomalies directly: outliers are few and different, so random axis-aligned splits isolate them in significantly fewer hops (shorter root-to-leaf path lengths) than clustered inliers.

1. **Imbalanced Payment Generator (`transaction_generator.py`):** Synthesizes 1,245 multi-dimensional transactions (`1,200` legitimate, `45` fraudulent; `3.61%` fraud rate) across spend, 1-hour velocity, distance from home, merchant risk, and transaction hour.
2. **Isolation Tree (`isolation_tree.py`):** Recursive random feature + threshold splitter with exact BST external path length estimator $c(n) = 2 H(n - 1) - \frac{2(n - 1)}{n}$.
3. **Isolation Forest Ensemble (`isolation_forest.py`):** Trains $T$ sub-sampled trees ($\psi = 256$), computes normalized anomaly scores $s(x, \psi) \in (0, 1]$, and calibrates decision boundaries by contamination quantile.
4. **Evaluation Benchmark & Tests (`evaluate_fraud.py`, `test_iforest.py`):** Compares Isolation Forest against an unsupervised Euclidean Z-Score baseline using ROC-AUC, PR-AUC, Precision, Recall, and F1, backed by 4 unit tests.

---

## 🏗️ Architecture

```
mini-projects/isolation-forest-fraud-detection/
├── transaction_generator.py  # Imbalanced payment transaction & fraud synthesizer
├── isolation_tree.py         # IsolationTree, random splits, & BST c(n) normalization
├── isolation_forest.py       # Sub-sampled iForest ensemble & contamination scorer
├── evaluate_fraud.py         # ROC-AUC / PR-AUC / F1 benchmark & risk inspection CLI
├── test_iforest.py           # 4-test unittest verification suite
└── README.md                 # Mathematical formulations and benchmarks
```

---

## 📐 Mathematical Formulations

### 1. BST Average Path Length Normalization
$$c(\psi) = 2 \left(\ln(\psi - 1) + \gamma\right) - \frac{2(\psi - 1)}{\psi}, \quad \gamma \approx 0.5772156649$$

### 2. Isolation Forest Anomaly Score
$$s(x, \psi) = 2^{-\frac{\mathbb{E}[h(x)]}{c(\psi)}}$$
- $s \to 1.0$: Strong anomaly (short average isolation path $\mathbb{E}[h(x)] \ll c(\psi)$).
- $s < 0.5$: Clear normal observation ($\mathbb{E}[h(x)] > c(\psi)$).

---

## 📊 Observed Benchmark Results ($N = 1,245$, `3.61%` Fraud)

- **Mean Legitimate Anomaly Score:** `0.4273` vs **Mean Fraud Anomaly Score:** `0.7096`
- **ROC-AUC:** **`1.0000`** | **PR-AUC:** **`1.0000`** | **Precision / Recall / F1:** **`1.0000`**
- **Confusion Matrix:** `[[1200, 0], [0, 45]]`

---

## 🚀 Quickstart & Usage

### 1. Run Fraud Benchmark & Top-Risk Transaction Inspection
```bash
python mini-projects/isolation-forest-fraud-detection/evaluate_fraud.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s mini-projects/isolation-forest-fraud-detection -t mini-projects/isolation-forest-fraud-detection -v
```
