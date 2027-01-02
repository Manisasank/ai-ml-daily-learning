"""
Synthetic Non-Linear Regression Dataset with Heavy-Tailed Outliers
Generates multivariate continuous data combining trigonometric waves,
polynomial interactions, and optional outlier spikes to benchmark MSE vs Huber GBDT.
"""

from typing import Tuple
import numpy as np
from sklearn.model_selection import train_test_split


def generate_nonlinear_regression_data(
    n_samples: int = 800,
    n_features: int = 6,
    outlier_fraction: float = 0.05,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create train/test regression splits with optional heavy-tailed training outliers.

    Returns:
        X_train, X_test, y_train, y_test
    """
    if n_samples < 50:
        raise ValueError(f"n_samples must be >= 50, got {n_samples}")
    if n_features < 3:
        raise ValueError(f"n_features must be >= 3, got {n_features}")
    if not 0.0 <= outlier_fraction <= 0.3:
        raise ValueError(f"outlier_fraction must be in [0, 0.3], got {outlier_fraction}")

    rng = np.random.RandomState(random_state)
    X = rng.uniform(-3.0, 3.0, size=(n_samples, n_features))

    # Non-linear ground-truth surface
    y_clean = (
        10.0 * np.sin(X[:, 0])
        + 4.5 * (X[:, 1] ** 2)
        - 3.5 * X[:, 0] * X[:, 2]
        + 6.0 * np.maximum(0.0, X[:, 2])
    )
    y = y_clean + rng.normal(0.0, 1.5, size=n_samples)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Inject heavy outliers only into training targets to evaluate Huber robustness
    if outlier_fraction > 0.0:
        n_outliers = max(1, int(round(len(y_train) * outlier_fraction)))
        out_idx = rng.choice(len(y_train), size=n_outliers, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_outliers)
        y_train = y_train.copy()
        y_train[out_idx] += signs * rng.uniform(35.0, 60.0, size=n_outliers)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = generate_nonlinear_regression_data()
    print(f"Train shape: {X_tr.shape} | Test shape: {X_te.shape}")
    print(f"Train target range: [{y_tr.min():.2f}, {y_tr.max():.2f}] (with 5% injected outliers)")
    print(f"Test target range : [{y_te.min():.2f}, {y_te.max():.2f}]")
