"""
Layer Normalization, GELU Feed-Forward Network, and Transformer Encoder Stack
Implements Pre-LN residual connections for stable deep representation learning.
"""

from typing import List, Optional, Tuple
import numpy as np

try:
    from .attention import MultiHeadAttention
except ImportError:
    from attention import MultiHeadAttention


class LayerNorm:
    """Layer Normalization across the feature dimension."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.d_model = d_model
        self.eps = eps
        self.gamma = np.ones((1, 1, d_model), dtype=np.float64)
        self.beta = np.zeros((1, 1, d_model), dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize tensor to zero mean and unit variance along last axis.

        Args:
            x: Tensor of shape (batch_size, seq_len, d_model).
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected feature dim {self.d_model}, got {x.shape[-1]}")

        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        normalized = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta


def gelu(x: np.ndarray) -> np.ndarray:
    """
    Gaussian Error Linear Unit (Hendrycks & Gimpel tanh approximation).
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


class PositionWiseFeedForward:
    """Two-layer position-wise MLP: d_model -> d_ff (GELU) -> d_model."""

    def __init__(self, d_model: int, d_ff: int, random_state: int = 42) -> None:
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"d_model and d_ff must be positive, got {d_model}, {d_ff}")

        rng = np.random.RandomState(random_state)
        self.w1 = rng.randn(d_model, d_ff) * np.sqrt(2.0 / d_model)
        self.b1 = np.zeros((1, 1, d_ff), dtype=np.float64)
        self.w2 = rng.randn(d_ff, d_model) * np.sqrt(1.0 / d_ff)
        self.b2 = np.zeros((1, 1, d_model), dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply position-wise non-linear projection."""
        hidden = gelu(np.matmul(x, self.w1) + self.b1)
        return np.matmul(hidden, self.w2) + self.b2


class TransformerEncoderBlock:
    """Single Pre-LN Transformer Encoder Layer with residual skip paths."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        random_state: int = 42
    ) -> None:
        self.norm1 = LayerNorm(d_model=d_model)
        self.attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, random_state=random_state)
        self.norm2 = LayerNorm(d_model=d_model)
        self.ffn = PositionWiseFeedForward(d_model=d_model, d_ff=d_ff, random_state=random_state + 100)

    def forward(
        self,
        x: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute Pre-LN self-attention and feed-forward residual sublayers.
        """
        normed_1 = self.norm1.forward(x)
        attn_out, attn_weights = self.attn.forward(normed_1, normed_1, normed_1, mask=mask)
        x_mid = x + attn_out

        normed_2 = self.norm2.forward(x_mid)
        ffn_out = self.ffn.forward(normed_2)
        output = x_mid + ffn_out
        return output, attn_weights


class TransformerEncoder:
    """Stack of N identical Pre-LN Transformer Encoder Blocks."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        random_state: int = 42
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.layers = [
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                random_state=random_state + idx * 10
            )
            for idx in range(num_layers)
        ]
        self.final_norm = LayerNorm(d_model=d_model)

    def forward(
        self,
        x: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Pass embeddings sequentially through all encoder layers.

        Returns:
            encoded: Contextualized representations of shape (batch_size, seq_len, d_model).
            all_attentions: List of attention weight matrices from each layer.
        """
        hidden = x
        all_attentions: List[np.ndarray] = []

        for block in self.layers:
            hidden, attn_weights = block.forward(hidden, mask=mask)
            all_attentions.append(attn_weights)

        return self.final_norm.forward(hidden), all_attentions


if __name__ == "__main__":
    rng = np.random.RandomState(42)
    x = rng.randn(2, 8, 32) * 5.0 + 3.0  # Unnormalized non-zero mean input

    ln = LayerNorm(d_model=32)
    normed = ln.forward(x)
    print(f"LayerNorm mean max abs : {np.max(np.abs(np.mean(normed, axis=-1))):.2e}")
    print(f"LayerNorm std mean      : {np.mean(np.std(normed, axis=-1)):.6f}")

    encoder = TransformerEncoder(num_layers=3, d_model=32, num_heads=4, d_ff=128, random_state=42)
    encoded, layer_attns = encoder.forward(x)

    print(f"Encoded output shape    : {encoded.shape}")
    print(f"Collected layer maps    : {len(layer_attns)} layers of shape {layer_attns[0].shape}")
    assert encoded.shape == x.shape
    assert len(layer_attns) == 3
    print("Transformer Encoder Block verification successful.")
