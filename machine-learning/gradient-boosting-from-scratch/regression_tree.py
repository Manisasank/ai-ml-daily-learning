"""
CART Regression Tree From Scratch in NumPy
Uses vectorized prefix-sum SSE reduction for O(D * N log N) exact split discovery
and retains leaf sample indices for custom loss leaf-value optimization.
"""

from typing import Optional
import numpy as np


class RegressionNode:
    """Internal split node or terminal leaf storing predicted mean and sample mask."""

    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["RegressionNode"] = None,
        right: Optional["RegressionNode"] = None,
        value: Optional[float] = None,
        sample_indices: Optional[np.ndarray] = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.sample_indices = sample_indices

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class RegressionTree:
    """CART Binary Regression Tree minimizing Sum of Squared Errors (SSE)."""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 4) -> None:
        if max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")
        if min_samples_split < 2:
            raise ValueError(f"min_samples_split must be >= 2, got {min_samples_split}")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Optional[RegressionNode] = None
        self.feature_importances_: np.ndarray = np.array([])

    @staticmethod
    def _best_split_vectorized(X: np.ndarray, y: np.ndarray) -> tuple:
        """
        Find exact split maximizing SSE reduction via sorted cumulative sums.
        Maximizing SSE_parent - (SSE_left + SSE_right) is equivalent to maximizing
        (S_left^2 / n_left) + (S_right^2 / n_right) - (S_total^2 / n).
        """
        n_samples, n_features = X.shape
        total_sum = float(np.sum(y))
        base_score = (total_sum * total_sum) / n_samples

        best_gain = 1e-12
        best_feat = None
        best_thresh = None

        for feat in range(n_features):
            order = np.argsort(X[:, feat], kind="mergesort")
            x_sorted = X[order, feat]
            y_sorted = y[order]

            # Valid split indices where consecutive feature values strictly differ
            diff_mask = x_sorted[:-1] < x_sorted[1:]
            if not np.any(diff_mask):
                continue

            cum_y = np.cumsum(y_sorted)[:-1]
            left_counts = np.arange(1, n_samples, dtype=np.float64)
            right_counts = n_samples - left_counts

            left_sums = cum_y
            right_sums = total_sum - left_sums

            scores = (left_sums ** 2) / left_counts + (right_sums ** 2) / right_counts - base_score
            scores[~diff_mask] = -np.inf

            best_pos = int(np.argmax(scores))
            gain = float(scores[best_pos])
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = float(0.5 * (x_sorted[best_pos] + x_sorted[best_pos + 1]))

        return best_feat, best_thresh, best_gain

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionTree":
        """Fit CART regression tree on features X and continuous targets y."""
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Invalid X or y dimensions")

        self.feature_importances_ = np.zeros(X.shape[1], dtype=np.float64)
        indices = np.arange(len(X))
        self.root = self._build(X, y, indices, depth=0)

        total_imp = float(np.sum(self.feature_importances_))
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray, depth: int) -> RegressionNode:
        n_samples = len(indices)
        leaf_mean = float(np.mean(y[indices]))

        if depth >= self.max_depth or n_samples < self.min_samples_split or np.var(y[indices]) < 1e-12:
            return RegressionNode(value=leaf_mean, sample_indices=indices)

        best_feat, best_thresh, best_gain = self._best_split_vectorized(X[indices], y[indices])
        if best_feat is None:
            return RegressionNode(value=leaf_mean, sample_indices=indices)

        self.feature_importances_[best_feat] += best_gain
        left_mask = X[indices, best_feat] <= best_thresh
        left_child = self._build(X, y, indices[left_mask], depth + 1)
        right_child = self._build(X, y, indices[~left_mask], depth + 1)

        return RegressionNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
        )

    def _predict_row(self, row: np.ndarray, node: RegressionNode) -> float:
        while not node.is_leaf:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return float(node.value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous target values for samples X."""
        if self.root is None:
            raise ValueError("RegressionTree is not fitted yet")
        return np.array([self._predict_row(row, self.root) for row in X], dtype=np.float64)


if __name__ == "__main__":
    from regression_data import generate_nonlinear_regression_data

    X_tr, X_te, y_tr, y_te = generate_nonlinear_regression_data(outlier_fraction=0.0)
    tree = RegressionTree(max_depth=5, min_samples_split=4).fit(X_tr, y_tr)
    preds = tree.predict(X_te)
    rmse = float(np.sqrt(np.mean((y_te - preds) ** 2)))
    print(f"Single CART RegressionTree (depth=5) Test RMSE: {rmse:.3f}")
    print(f"Feature Importances: {np.round(tree.feature_importances_, 3)}")
