"""
Synthetic Credit Card Transaction & Fraud Dataset Generator
Synthesizes normal payment activity clusters alongside multi-dimensional
fraudulent outlier patterns (unusual spend spikes, rapid velocity, odd hours).
"""

from typing import List, Tuple
import numpy as np


FEATURE_NAMES: List[str] = [
    "amount_log_usd",
    "tx_velocity_1h",
    "distance_from_home_km",
    "merchant_risk_score",
    "hour_of_day",
]


def generate_transaction_dataset(
    n_normal: int = 1200,
    n_fraud: int = 45,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Generate imbalanced transaction dataset (0 = legitimate, 1 = fraudulent).

    Args:
        n_normal: Number of legitimate transaction records.
        n_fraud: Number of anomalous/fraudulent transaction records.
        random_state: Reproducibility seed.

    Returns:
        X: Feature matrix of shape (n_normal + n_fraud, 5).
        y: Binary label array (0 = normal, 1 = fraud).
        feature_names: Ordered feature descriptors.
    """
    if n_normal < 50 or n_fraud < 5:
        raise ValueError("Need at least 50 normal and 5 fraud samples")

    rng = np.random.RandomState(random_state)

    # Legitimate transactions: moderate amount, low velocity, near home, daytime/evening
    normal = np.column_stack([
        rng.normal(3.6, 0.7, size=n_normal),
        rng.poisson(1.2, size=n_normal) + rng.normal(0.0, 0.25, size=n_normal),
        np.abs(rng.normal(12.0, 8.0, size=n_normal)),
        rng.beta(2.0, 8.0, size=n_normal),
        np.clip(rng.normal(14.5, 3.8, size=n_normal), 0.0, 23.9),
    ])

    # Fraudulent anomalies: high spend, burst velocity, distant geography, high risk
    fraud = np.column_stack([
        rng.uniform(6.0, 8.4, size=n_fraud),
        rng.uniform(5.0, 12.0, size=n_fraud),
        rng.uniform(80.0, 450.0, size=n_fraud),
        rng.uniform(0.65, 0.99, size=n_fraud),
        rng.choice([1.5, 2.5, 3.5, 23.0], size=n_fraud) + rng.normal(0.0, 0.6, size=n_fraud),
    ])

    X = np.vstack([normal, fraud]).astype(np.float64)
    y = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_fraud, dtype=int)])

    perm = rng.permutation(len(y))
    return X[perm], y[perm], list(FEATURE_NAMES)


if __name__ == "__main__":
    X, y, feats = generate_transaction_dataset()
    fraud_rate = float(np.mean(y))
    print(f"Transactions generated: {X.shape} | Fraud rate: {fraud_rate:.2%} ({int(np.sum(y))} fraud)")
    print(f"Features: {feats}")
    print(f"Mean legitimate log-amount : {np.mean(X[y == 0, 0]):.2f} vs fraud: {np.mean(X[y == 1, 0]):.2f}")
