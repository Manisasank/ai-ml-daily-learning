"""
Isolation Forest Ensemble Anomaly Detector
Aggregates path lengths across randomized sub-sampled Isolation Trees
and computes normalized anomaly scores s(x, psi) in (0, 1].
"""

import math
from typing import List
import numpy as np

try:
    from .isolation_tree import IsolationTree, average_path_length
    from .transaction_generator import generate_transaction_dataset
except ImportError:
    from isolation_tree import IsolationTree, average_path_length
    from transaction_generator import generate_transaction_dataset


class IsolationForest:
    """Unsupervised Isolation Forest ensemble for outlier & fraud scoring."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int = 256,
        contamination: float = 0.04,
        random_state: int = 42,
    ) -> None:
        if n_estimators <= 0:
            raise ValueError(f"n_estimators must be positive, got {n_estimators}")
        if max_samples < 4:
            raise ValueError(f"max_samples must be >= 4, got {max_samples}")
        if not 0.0 < contamination < 0.5:
            raise ValueError(f"contamination must be in (0, 0.5), got {contamination}")

        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

        self.trees: List[IsolationTree] = []
        self.sample_size_: int = 0
        self.c_norm_: float = 1.0
        self.threshold_: float = 0.5

    def fit(self, X: np.ndarray) -> "IsolationForest":
        """Fit ensemble of sub-sampled Isolation Trees and calibrate threshold."""
        if X.ndim != 2 or len(X) < 4:
            raise ValueError("X must be a 2D array with at least 4 samples")

        n_samples = X.shape[0]
        self.sample_size_ = min(self.max_samples, n_samples)
        height_limit = max(1, int(math.ceil(math.log2(self.sample_size_))))
        self.c_norm_ = average_path_length(self.sample_size_)

        rng = np.random.RandomState(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):
            sub_idx = rng.choice(n_samples, size=self.sample_size_, replace=False)
            tree = IsolationTree(height_limit=height_limit, random_state=int(rng.randint(0, 1_000_000)))
            tree.fit(X[sub_idx])
            self.trees.append(tree)

        train_scores = self.anomaly_score(X)
        self.threshold_ = float(np.quantile(train_scores, 1.0 - self.contamination))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute normalized anomaly score s(x, psi) = 2^(-E[h(x)] / c(psi)).
        Higher scores closer to 1.0 indicate strong isolation (anomalies).
        """
        if not self.trees:
            raise ValueError("IsolationForest must be fitted before calling anomaly_score()")
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X.shape}")

        mean_depths = np.array([
            np.mean([tree.path_length(row) for tree in self.trees])
            for row in X
        ], dtype=np.float64)

        return np.power(2.0, -(mean_depths / max(self.c_norm_, 1e-9)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary outlier flags (1 = fraud/anomaly, 0 = legitimate)."""
        scores = self.anomaly_score(X)
        return (scores >= self.threshold_).astype(int)


if __name__ == "__main__":
    X, y, _ = generate_transaction_dataset(n_normal=1200, n_fraud=45, random_state=42)
    iforest = IsolationForest(n_estimators=100, max_samples=256, contamination=45 / 1245, random_state=42).fit(X)
    scores = iforest.anomaly_score(X)
    print(f"Threshold (1 - contamination): {iforest.threshold_:.4f}")
    print(f"Mean legitimate anomaly score: {np.mean(scores[y == 0]):.4f}")
    print(f"Mean fraud anomaly score     : {np.mean(scores[y == 1]):.4f}")
