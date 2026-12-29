"""
Core CNN Building Blocks: MaxPool2D, ReLU, Flatten, Dense, and SoftmaxCrossEntropy
Implemented from scratch in NumPy with exact backward gradient routing.
"""

from typing import Tuple
import numpy as np


class ReLU:
    """Element-wise Rectified Linear Unit."""

    def __init__(self) -> None:
        self._mask: np.ndarray = np.array([])

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, 0.0)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return np.where(self._mask, d_out, 0.0)


class MaxPool2D:
    """Non-overlapping 2D Max Pooling layer with exact max-index backward routing."""

    def __init__(self, pool_size: int = 2) -> None:
        if pool_size <= 1:
            raise ValueError(f"pool_size must be > 1, got {pool_size}")
        self.pool_size = pool_size
        self._cache_shape: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._cache_max_mask: np.ndarray = np.array([])

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (N, C, H, W), got shape {x.shape}")
        n, c, h, w = x.shape
        k = self.pool_size
        if h % k != 0 or w % k != 0:
            raise ValueError(f"Spatial dims {(h, w)} must be divisible by pool_size={k}")

        self._cache_shape = x.shape
        h_out, w_out = h // k, w // k

        blocks = x.reshape(n, c, h_out, k, w_out, k).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h_out, w_out, k * k)
        max_vals = np.max(blocks, axis=-1)
        # Mask identifying winning maximum location(s) inside each pooling window
        max_idx = np.argmax(blocks, axis=-1)
        mask = np.zeros_like(blocks, dtype=np.float64)
        n_idx, c_idx, hy_idx, wx_idx = np.ogrid[:n, :c, :h_out, :w_out]
        mask[n_idx, c_idx, hy_idx, wx_idx, max_idx] = 1.0
        self._cache_max_mask = mask
        return max_vals

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        n, c, h, w = self._cache_shape
        k = self.pool_size
        h_out, w_out = h // k, w // k

        routed = self._cache_max_mask * d_out[:, :, :, :, np.newaxis]
        return routed.reshape(n, c, h_out, w_out, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


class Flatten:
    """Flatten 4D feature maps (N, C, H, W) into 2D dense vectors (N, C*H*W)."""

    def __init__(self) -> None:
        self._input_shape: Tuple[int, ...] = ()

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out.reshape(self._input_shape)


class Dense:
    """Fully connected linear transformation with He initialization and Momentum SGD."""

    def __init__(self, in_features: int, out_features: int, random_state: int = 42) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Dense dimensions must be positive")
        rng = np.random.RandomState(random_state)
        self.weights = rng.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.biases = np.zeros((1, out_features), dtype=np.float64)

        self.d_weights = np.zeros_like(self.weights)
        self.d_biases = np.zeros_like(self.biases)
        self.v_w = np.zeros_like(self.weights)
        self.v_b = np.zeros_like(self.biases)
        self._cache_input: np.ndarray = np.array([])

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_input = x
        return x @ self.weights + self.biases

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        self.d_weights = self._cache_input.T @ d_out
        self.d_biases = np.sum(d_out, axis=0, keepdims=True)
        return d_out @ self.weights.T

    def update_params(self, lr: float, momentum: float = 0.9) -> None:
        self.v_w = momentum * self.v_w - lr * self.d_weights
        self.weights += self.v_w

        self.v_b = momentum * self.v_b - lr * self.d_biases
        self.biases += self.v_b


class SoftmaxCrossEntropyLoss:
    """Fused Softmax activation and Categorical Cross-Entropy loss."""

    def __init__(self) -> None:
        self._probs: np.ndarray = np.array([])
        self._targets: np.ndarray = np.array([])

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray]:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        self._probs = probs
        self._targets = np.asarray(y_true, dtype=np.int64)
        batch_size = logits.shape[0]
        correct_probs = probs[np.arange(batch_size), self._targets]
        loss = float(-np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))
        return loss, probs

    def backward(self) -> np.ndarray:
        batch_size = self._probs.shape[0]
        grad = self._probs.copy()
        grad[np.arange(batch_size), self._targets] -= 1.0
        return grad / batch_size


if __name__ == "__main__":
    # Verify MaxPool2D forward & backward routing
    x = np.array([[[[1.0, 3.0, 2.0, 0.0],
                    [4.0, 2.0, 1.0, 5.0],
                    [0.0, 6.0, 7.0, 2.0],
                    [1.0, 2.0, 3.0, 8.0]]]])
    pool = MaxPool2D(pool_size=2)
    pooled = pool.forward(x)
    d_in = pool.backward(np.ones_like(pooled))
    print("MaxPool2D output:\n", pooled[0, 0])
    print("Routed gradient:\n", d_in[0, 0])
    assert np.array_equal(pooled[0, 0], np.array([[4.0, 5.0], [6.0, 8.0]]))
    assert np.sum(d_in) == 4.0
    print("CNN layers verification successful.")
