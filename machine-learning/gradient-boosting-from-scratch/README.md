# Gradient Boosted Decision Trees (GBDT) From Scratch in NumPy

A fast, pure-NumPy implementation of Friedman's **Gradient Boosted Regression Trees (GBDT)** supporting both **Squared Error** and **Outlier-Robust Huber M-Regression** loss, vectorized prefix-sum CART splitting, stochastic subsampling, and stagewise convergence diagnostics.

---

## 📌 Project Overview

Gradient Boosting sequentially fits shallow decision trees to negative functional gradients (pseudo-residuals) of a differentiable loss. Under heavy-tailed training outliers, standard L2 Squared Error loss allows extreme residuals to dominate tree splits and leaf predictions. **Huber Loss** smoothly clips gradients beyond threshold $\delta$ and applies median-centered terminal leaf updates:

1. **Non-Linear Surface & Outliers (`regression_data.py`):** Synthesizes trigonometric + polynomial interactions across 6 features with `5%` heavy-tailed training outliers.
2. **Vectorized CART RegressionTree (`regression_tree.py`):** Finds exact variance-reduction splits in $O(D N \log N)$ using sorted prefix sums and retains terminal sample indices.
3. **Gradient Boosting Machine (`gbdt.py`):** Implements `squared_error` and `huber` losses, exact Huber leaf optimization, learning-rate shrinkage, stochastic subsampling, and `staged_predict()`.
4. **Robustness Benchmark & Tests (`evaluate_gbdt.py`, `test_gbdt.py`):** Compares Single CART vs. Squared GBDT vs. Huber GBDT, exports `outputs/gbdt_convergence.png`, and verifies behavior with 4 unit tests.

---

## 📊 Stagewise Convergence Under 5% Training Outliers

![GBDT Stagewise Convergence](outputs/gbdt_convergence.png)

### Observed Benchmark Results ($N = 800$, 25% Clean Test Split, 5% Train Outliers)

| Model | Out-of-Sample RMSE (↓) | Out-of-Sample MAE (↓) | Test $R^2$ (↑) |
| :--- | :---: | :---: | :---: |
| **Single CART Tree** (`max_depth=5`) | 11.1805 | 8.4107 | 0.6621 |
| **GBDT (Squared Error)** (`100` trees, `lr=0.1`) | 5.5849 | 4.3279 | 0.9157 |
| **GBDT (Huber Loss)** (`100` trees, `lr=0.1, alpha=0.85`) | **4.2057** | **3.1892** | **0.9522** |

---

## 📐 Mathematical Formulations

### 1. Stagewise Additive Model
$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

### 2. Huber Pseudo-Residuals & Optimal Terminal Leaf Update
$$r_{im} = \begin{cases} y_i - F_{m-1}(x_i) & \text{if } |y_i - F_{m-1}(x_i)| \le \delta_m \\ \delta_m \cdot \operatorname{sign}(y_i - F_{m-1}(x_i)) & \text{otherwise} \end{cases}$$
$$\gamma_{jm} = \tilde{r}_{jm} + \frac{1}{|R_{jm}|} \sum_{x_i \in R_{jm}} \operatorname{clip}\left(y_i - F_{m-1}(x_i) - \tilde{r}_{jm},\; -\delta_m,\; +\delta_m\right)$$

---

## 🚀 Quickstart & Usage

### 1. Run Benchmark & Generate Convergence Curve
```bash
python machine-learning/gradient-boosting-from-scratch/evaluate_gbdt.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s machine-learning/gradient-boosting-from-scratch -t machine-learning/gradient-boosting-from-scratch -v
```
