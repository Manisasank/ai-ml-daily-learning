# Collaborative Filtering & Matrix Factorization Movie Recommender

An end-to-end Recommender Systems project built from scratch in Python and NumPy, comparing **User-Based Neighborhood Collaborative Filtering** against **Biased Matrix Factorization (Funk-SVD)** trained with $L_2$-regularized Stochastic Gradient Descent.

---

## 📌 Project Overview

Recommender engines predict user preferences over sparse user-item interaction matrices where most entries are unobserved. This project implements:

1. **Latent-Factor Ratings Synthesizer (`ratings_generator.py`):** Generates deterministic sparse user-item explicit ratings (`1.0 - 5.0`) across a 20-movie genre catalog with stratified train/test holdout masking.
2. **User-Based Collaborative Filtering (`user_cf.py`):** Computes mean-centered cosine similarity across co-rated items and aggregates Top-$K$ positive neighbor deviations.
3. **Biased Matrix Factorization SVD (`matrix_factorization.py`):** Learns user biases ($b_u$), item biases ($b_i$), and $k$-dimensional latent taste vectors ($\mathbf{p}_u, \mathbf{q}_i$) via $L_2$-regularized SGD.
4. **Evaluation Suite & Recommender CLI (`evaluate_recommender.py` & `test_recommender.py`):** Benchmarks held-out **RMSE** and **MAE** against a user-mean baseline and recommends Top-5 unseen titles.

---

## 🏗️ Architecture

```
mini-projects/collaborative-filtering-recommender/
├── ratings_generator.py      # Deterministic sparse ratings generator & train/test split
├── user_cf.py                # Mean-centered user-user cosine collaborative filtering
├── matrix_factorization.py   # Biased Funk-SVD trained with L2-regularized SGD
├── evaluate_recommender.py   # Held-out RMSE/MAE benchmark & Top-5 recommendation CLI
├── test_recommender.py       # 4-test unittest suite
└── README.md                 # Mathematical formulations and benchmarks
```

---

## 📐 Mathematical Formulations

### 1. User-Based Collaborative Filtering Prediction
$$\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in N_i^k(u)} \operatorname{sim}(u, v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in N_i^k(u)} |\operatorname{sim}(u, v)|}$$

### 2. Biased Matrix Factorization Objective
$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i$$
$$\min_{b_*, \mathbf{p}_*, \mathbf{q}_*} \sum_{(u,i) \in \mathcal{K}} \left(r_{ui} - \hat{r}_{ui}\right)^2 + \lambda \left(b_u^2 + b_i^2 + \|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2\right)$$

---

## 📊 Observed Benchmark Results (140 Users × 20 Movies, 20% Holdout)

| Model | Held-Out Test RMSE (↓) | Held-Out Test MAE (↓) |
| :--- | :---: | :---: |
| **User-Mean Baseline** | 1.4000 | 1.1345 |
| **User-Based CF** (`k=15`) | 1.2644 | 1.0056 |
| **Matrix Factorization SVD** (`k=5, reg=0.12`) | **1.0951** | **0.9060** |

---

## 🚀 Quickstart & Usage

### 1. Run Evaluation Benchmark & Personalized Recommendations
```bash
python mini-projects/collaborative-filtering-recommender/evaluate_recommender.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s mini-projects/collaborative-filtering-recommender -t mini-projects/collaborative-filtering-recommender -v
```
