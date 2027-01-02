"""
Gradient Boosted Decision Trees (GBDT) Regressor From Scratch
Implements Friedman's Gradient Boosting machine with Squared Error and
outlier-robust Huber M-regression loss, shrinkage, and subsampling.
"""

from typing import Generator, List
import numpy as np

try:
    from .regression_tree import RegressionNode, RegressionTree
except ImportError:
    from regression_tree import RegressionNode, RegressionTree


class GradientBoostingRegressor:
    """Additive stagewise tree ensemble optimizing differentiable regression losses."""

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 4,
        loss: str = "squared_error",
        huber_alpha: float = 0.85,
        subsample: float = 1.0,
        random_state: int = 42,
    ) -> None:
        if n_estimators <= 0:
            raise ValueError(f"n_estimators must be positive, got {n_estimators}")
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}")
        if loss not in ("squared_error", "huber"):
            raise ValueError(f"Unsupported loss '{loss}', choose 'squared_error' or 'huber'")
        if not 0.1 <= subsample <= 1.0:
            raise ValueError(f"subsample must be in [0.1, 1.0], got {subsample}")

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.loss = loss
        self.huber_alpha = huber_alpha
        self.subsample = subsample
        self.random_state = random_state

        self.init_prediction_: float = 0.0
        self.trees: List[RegressionTree] = []
        self.feature_importances_: np.ndarray = np.array([])
        self.train_loss_history_: List[float] = []

    def _update_huber_leaves(
        self,
        node: RegressionNode,
        raw_residuals: np.ndarray,
        delta: float,
    ) -> None:
        """Apply exact Friedman (2001) Huber optimal leaf adjustment at terminal nodes."""
        if node.is_leaf:
            leaf_res = raw_residuals[node.sample_indices]
            med = float(np.median(leaf_res))
            clipped_diff = np.clip(leaf_res - med, -delta, delta)
            node.value = med + float(np.mean(clipped_diff))
            return
        self._update_huber_leaves(node.left, raw_residuals, delta)
        self._update_huber_leaves(node.right, raw_residuals, delta)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressor":
        """Train stagewise additive tree ensemble on (X, y)."""
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Invalid training data dimensions")

        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)

        # Initial constant F_0(x)
        if self.loss == "huber":
            self.init_prediction_ = float(np.median(y))
        else:
            self.init_prediction_ = float(np.mean(y))

        f_pred = np.full(n_samples, self.init_prediction_, dtype=np.float64)
        self.trees = []
        self.feature_importances_ = np.zeros(n_features, dtype=np.float64)
        self.train_loss_history_ = []

        sub_n = max(4, int(round(n_samples * self.subsample)))

        for _ in range(self.n_estimators):
            raw_residuals = y - f_pred

            if self.loss == "huber":
                abs_res = np.abs(raw_residuals)
                delta = max(float(np.quantile(abs_res, self.huber_alpha)), 1e-6)
                pseudo_residuals = np.where(
                    abs_res <= delta,
                    raw_residuals,
                    delta * np.sign(raw_residuals),
                )
            else:
                delta = 0.0
                pseudo_residuals = raw_residuals

            if self.subsample < 1.0:
                idx = rng.choice(n_samples, size=sub_n, replace=False)
            else:
                idx = np.arange(n_samples)

            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
            ).fit(X[idx], pseudo_residuals[idx])

            if self.loss == "huber":
                self._update_huber_leaves(tree.root, raw_residuals[idx], delta)

            f_pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
            self.feature_importances_ += tree.feature_importances_
            self.train_loss_history_.append(float(np.mean((y - f_pred) ** 2)))

        total_imp = float(np.sum(self.feature_importances_))
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def staged_predict(self, X: np.ndarray) -> Generator[np.ndarray, None, None]:
        """Yield predictions after each boosting stage m = 1..M."""
        if not self.trees:
            raise ValueError("Model must be fitted before staged_predict()")

        current = np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
        for tree in self.trees:
            current = current + self.learning_rate * tree.predict(X)
            yield current.copy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous targets using full ensemble."""
        if not self.trees:
            raise ValueError("Model must be fitted before predict()")
        out = np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
        for tree in self.trees:
            out += self.learning_rate * tree.predict(X)
        return out


if __name__ == "__main__":
    from regression_data import generate_nonlinear_regression_data

    X_tr, X_te, y_tr, y_te = generate_nonlinear_regression_data(outlier_fraction=0.05)
    gb_mse = GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, loss="squared_error").fit(X_tr, y_tr)
    gb_hub = GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, loss="huber").fit(X_tr, y_tr)

    rmse_mse = float(np.sqrt(np.mean((y_te - gb_mse.predict(X_te)) ** 2)))
    rmse_hub = float(np.sqrt(np.mean((y_te - gb_hub.predict(X_te)) ** 2)))
    print(f"With 5% Heavy Outliers -> Squared GBDT Test RMSE: {rmse_mse:.3f}")
    print(f"With 5% Heavy Outliers -> Huber GBDT Test RMSE  : {rmse_hub:.3f}")
