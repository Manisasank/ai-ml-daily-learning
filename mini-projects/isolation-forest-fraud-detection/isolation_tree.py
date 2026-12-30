"""
Isolation Tree (iTree) & Average Path Length Normalization
Implements random axis-aligned binary space partitioning and Liu et al. (2008)
BST external-node path length estimation c(n).
"""

import math
from typing import Optional
import numpy as np


EULER_MASCHERONI = 0.5772156649


def average_path_length(n: int) -> float:
    """
    Compute average path length c(n) of an unsuccessful search in a Binary Search Tree.
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    harmonic = math.log(n - 1) + EULER_MASCHERONI
    return 2.0 * harmonic - (2.0 * (n - 1) / n)


class IsolationTreeNode:
    """Node inside a single randomized Isolation Tree."""

    def __init__(
        self,
        size: int,
        split_feature: Optional[int] = None,
        split_value: Optional[float] = None,
        left: Optional["IsolationTreeNode"] = None,
        right: Optional["IsolationTreeNode"] = None,
    ) -> None:
        self.size = size
        self.split_feature = split_feature
        self.split_value = split_value
        self.left = left
        self.right = right

    @property
    def is_external(self) -> bool:
        return self.left is None and self.right is None


class IsolationTree:
    """Single randomized binary partition tree isolating outlier observations early."""

    def __init__(self, height_limit: int, random_state: int = 42) -> None:
        if height_limit <= 0:
            raise ValueError(f"height_limit must be positive, got {height_limit}")
        self.height_limit = height_limit
        self.random_state = random_state
        self.root: Optional[IsolationTreeNode] = None

    def fit(self, X_sub: np.ndarray) -> "IsolationTree":
        """Recursively build randomized split tree over sub-sample X_sub."""
        if X_sub.ndim != 2 or len(X_sub) == 0:
            raise ValueError("X_sub must be a non-empty 2D array")
        rng = np.random.RandomState(self.random_state)
        self.root = self._build(X_sub, depth=0, rng=rng)
        return self

    def _build(self, X: np.ndarray, depth: int, rng: np.random.RandomState) -> IsolationTreeNode:
        n_samples, n_features = X.shape
        if depth >= self.height_limit or n_samples <= 1:
            return IsolationTreeNode(size=n_samples)

        mins = np.min(X, axis=0)
        maxs = np.max(X, axis=0)
        valid_features = np.where((maxs - mins) > 1e-12)[0]
        if len(valid_features) == 0:
            return IsolationTreeNode(size=n_samples)

        feat = int(rng.choice(valid_features))
        split_val = float(rng.uniform(mins[feat], maxs[feat]))

        left_mask = X[:, feat] < split_val
        # Avoid degenerate empty split when split_val hits numerical edge
        if not np.any(left_mask) or np.all(left_mask):
            return IsolationTreeNode(size=n_samples)

        left_node = self._build(X[left_mask], depth + 1, rng)
        right_node = self._build(X[~left_mask], depth + 1, rng)
        return IsolationTreeNode(
            size=n_samples,
            split_feature=feat,
            split_value=split_val,
            left=left_node,
            right=right_node,
        )

    def path_length(self, x: np.ndarray) -> float:
        """Compute adjusted traversal depth h(x) + c(external_size) for one sample."""
        if self.root is None:
            raise ValueError("IsolationTree must be fitted before calling path_length()")

        node = self.root
        depth = 0.0
        while not node.is_external:
            depth += 1.0
            if x[node.split_feature] < node.split_value:
                node = node.left
            else:
                node = node.right
        return depth + average_path_length(node.size)


if __name__ == "__main__":
    rng = np.random.RandomState(42)
    normal_cluster = rng.normal(0.0, 1.0, size=(200, 4))
    outlier = np.array([8.0, 8.0, 8.0, 8.0])
    inlier = np.array([0.0, 0.0, 0.0, 0.0])

    tree = IsolationTree(height_limit=8, random_state=42).fit(normal_cluster)
    h_out = tree.path_length(outlier)
    h_in = tree.path_length(inlier)
    print(f"c(200) normalization constant: {average_path_length(200):.4f}")
    print(f"Inlier path length : {h_in:.2f} vs Outlier path length: {h_out:.2f}")
    assert h_out < h_in
    print("IsolationTree verification successful.")
