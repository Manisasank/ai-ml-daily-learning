"""
2D Convolutional Layer (Conv2D) From Scratch in NumPy
Supports arbitrary input channels, output filters, padding, stride,
He initialization, and exact analytical gradients via vectorized einsum.
"""

from typing import Tuple
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv2D:
    """2D Spatial Convolution Layer with Momentum SGD updates."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        random_state: int = 42,
    ) -> None:
        if in_channels <= 0 or out_channels <= 0 or kernel_size <= 0 or stride <= 0 or padding < 0:
            raise ValueError("Invalid Conv2D hyperparameters")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        rng = np.random.RandomState(random_state)
        fan_in = in_channels * kernel_size * kernel_size
        self.weights = rng.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / fan_in)
        self.biases = np.zeros(out_channels, dtype=np.float64)

        self.d_weights = np.zeros_like(self.weights)
        self.d_biases = np.zeros_like(self.biases)
        self.v_w = np.zeros_like(self.weights)
        self.v_b = np.zeros_like(self.biases)

        self._cache_input_shape: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._cache_windows: np.ndarray = np.array([])

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward convolution pass on 4D tensor (N, C_in, H, W).
        """
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected shape (N, {self.in_channels}, H, W), got {x.shape}")

        self._cache_input_shape = x.shape
        p = self.padding
        k = self.kernel_size
        s = self.stride

        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant") if p > 0 else x
        windows = sliding_window_view(x_pad, (k, k), axis=(2, 3))[:, :, ::s, ::s, :, :]
        self._cache_windows = windows

        out = np.einsum("nihwkl,oikl->nohw", windows, self.weights) + self.biases[None, :, None, None]
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        """
        Compute gradients dL/dW, dL/db, and dL/dX from upstream gradient d_out.
        """
        n, _, h_in, w_in = self._cache_input_shape
        _, _, h_out, w_out = d_out.shape
        p = self.padding
        k = self.kernel_size
        s = self.stride

        self.d_biases = np.sum(d_out, axis=(0, 2, 3))
        self.d_weights = np.einsum("nohw,nihwkl->oikl", d_out, self._cache_windows)

        d_windows = np.einsum("nohw,oikl->nihwkl", d_out, self.weights)
        h_pad = h_in + 2 * p
        w_pad = w_in + 2 * p
        d_x_pad = np.zeros((n, self.in_channels, h_pad, w_pad), dtype=np.float64)

        for ky in range(k):
            y_end = ky + s * h_out
            for kx in range(k):
                x_end = kx + s * w_out
                d_x_pad[:, :, ky:y_end:s, kx:x_end:s] += d_windows[:, :, :, :, ky, kx]

        if p > 0:
            return d_x_pad[:, :, p:-p, p:-p]
        return d_x_pad

    def update_params(self, lr: float, momentum: float = 0.9) -> None:
        """Apply SGD with momentum updates to filter weights and biases."""
        self.v_w = momentum * self.v_w - lr * self.d_weights
        self.weights += self.v_w

        self.v_b = momentum * self.v_b - lr * self.d_biases
        self.biases += self.v_b


if __name__ == "__main__":
    # Analytical vs numerical finite-difference gradient verification
    rng = np.random.RandomState(7)
    x = rng.randn(2, 2, 6, 6)
    conv = Conv2D(in_channels=2, out_channels=3, kernel_size=3, stride=1, padding=1, random_state=7)
    d_out = rng.randn(2, 3, 6, 6)

    out = conv.forward(x)
    d_x = conv.backward(d_out)

    # Check weight gradient at random entry (1, 0, 2, 1)
    eps = 1e-6
    orig_w = conv.weights[1, 0, 2, 1]
    conv.weights[1, 0, 2, 1] = orig_w + eps
    loss_plus = float(np.sum(conv.forward(x) * d_out))
    conv.weights[1, 0, 2, 1] = orig_w - eps
    loss_minus = float(np.sum(conv.forward(x) * d_out))
    conv.weights[1, 0, 2, 1] = orig_w

    num_grad = (loss_plus - loss_minus) / (2.0 * eps)
    ana_grad = float(conv.d_weights[1, 0, 2, 1])
    diff = abs(num_grad - ana_grad)
    print(f"Conv2D output shape  : {out.shape}")
    print(f"Numerical dW         : {num_grad:.8f}")
    print(f"Analytical dW        : {ana_grad:.8f} (diff={diff:.2e})")
    assert diff < 1e-7
    print("Conv2D analytical gradient check passed.")
