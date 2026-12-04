"""
Scaled Dot-Product Attention & Multi-Head Attention Mechanism
Pure NumPy implementation supporting self-attention, cross-attention,
and additive causal/padding masks.
"""

from typing import Optional, Tuple
import numpy as np


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Numerically stable softmax preventing exponential overflow.

    Args:
        logits: Input array of unnormalized scores.
        axis: Dimension along which softmax is normalized.

    Returns:
        Probability array of identical shape summing to 1.0 along axis.
    """
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + mask) @ V.

    Args:
        query: Tensor of shape (..., seq_len_q, d_k).
        key: Tensor of shape (..., seq_len_k, d_k).
        value: Tensor of shape (..., seq_len_k, d_v).
        mask: Optional additive mask broadcastable to (..., seq_len_q, seq_len_k).

    Returns:
        output: Attended values of shape (..., seq_len_q, d_v).
        attention_weights: Softmax attention matrix of shape (..., seq_len_q, seq_len_k).
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(f"Query depth ({query.shape[-1]}) must match key depth ({key.shape[-1]})")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(f"Key length ({key.shape[-2]}) must match value length ({value.shape[-2]})")

    d_k = float(query.shape[-1])
    # Transpose last two dimensions of key: (..., d_k, seq_len_k)
    scores = np.matmul(query, np.swapaxes(key, -2, -1)) / np.sqrt(d_k)

    if mask is not None:
        scores = scores + mask

    attention_weights = stable_softmax(scores, axis=-1)
    output = np.matmul(attention_weights, value)
    return output, attention_weights


def _glorot_uniform(in_dim: int, out_dim: int, rng: np.random.RandomState) -> np.ndarray:
    """Xavier/Glorot uniform initialization for linear projection matrices."""
    limit = np.sqrt(6.0 / (in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(in_dim, out_dim))


class MultiHeadAttention:
    """
    Multi-Head Attention projecting Q, K, V into h parallel subspaces.
    """

    def __init__(self, d_model: int, num_heads: int, random_state: int = 42) -> None:
        if d_model <= 0 or num_heads <= 0:
            raise ValueError(f"d_model and num_heads must be positive, got {d_model}, {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        rng = np.random.RandomState(random_state)
        self.w_q = _glorot_uniform(d_model, d_model, rng)
        self.w_k = _glorot_uniform(d_model, d_model, rng)
        self.w_v = _glorot_uniform(d_model, d_model, rng)
        self.w_o = _glorot_uniform(d_model, d_model, rng)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """Reshape (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)."""
        batch_size, seq_len, _ = x.shape
        reshaped = x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return np.transpose(reshaped, (0, 2, 1, 3))

    def _combine_heads(self, x: np.ndarray) -> np.ndarray:
        """Reshape (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)."""
        batch_size, _, seq_len, _ = x.shape
        transposed = np.transpose(x, (0, 2, 1, 3))
        return transposed.reshape(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Execute multi-head attention pass.

        Args:
            query: Tensor of shape (batch_size, seq_len_q, d_model).
            key: Tensor of shape (batch_size, seq_len_k, d_model).
            value: Tensor of shape (batch_size, seq_len_k, d_model).
            mask: Optional additive mask broadcastable to (batch, num_heads, seq_len_q, seq_len_k).

        Returns:
            output: Projected tensor of shape (batch_size, seq_len_q, d_model).
            attention_weights: Weights of shape (batch_size, num_heads, seq_len_q, seq_len_k).
        """
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("query, key, and value must be 3D tensors (batch, seq_len, d_model)")

        q_proj = self._split_heads(np.matmul(query, self.w_q))
        k_proj = self._split_heads(np.matmul(key, self.w_k))
        v_proj = self._split_heads(np.matmul(value, self.w_v))

        context, attention_weights = scaled_dot_product_attention(q_proj, k_proj, v_proj, mask=mask)
        concat = self._combine_heads(context)
        output = np.matmul(concat, self.w_o)
        return output, attention_weights


if __name__ == "__main__":
    from embeddings import create_causal_mask

    rng = np.random.RandomState(42)
    x = rng.randn(2, 6, 32)
    mha = MultiHeadAttention(d_model=32, num_heads=4, random_state=42)

    out_self, weights_self = mha.forward(x, x, x)
    causal_mask = create_causal_mask(seq_len=6)
    out_causal, weights_causal = mha.forward(x, x, x, mask=causal_mask)

    row_sums = np.sum(weights_self, axis=-1)
    future_leak = np.max(np.triu(weights_causal[0, 0], k=1))

    print(f"Multi-Head output shape    : {out_self.shape}")
    print(f"Attention weights shape    : {weights_self.shape}")
    print(f"Max deviation in row sums  : {np.max(np.abs(row_sums - 1.0)):.2e}")
    print(f"Max causal future leakage  : {future_leak:.2e}")
    assert np.allclose(row_sums, 1.0)
    assert future_leak < 1e-8
    print("Multi-Head Attention verification successful.")
