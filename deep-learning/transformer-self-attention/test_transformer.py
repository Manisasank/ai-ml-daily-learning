"""Unit tests for the pure-NumPy Transformer Self-Attention package."""

import unittest
import numpy as np

from embeddings import (
    TokenEmbedding,
    SinusoidalPositionalEncoding,
    create_causal_mask,
    create_padding_mask,
)
from attention import (
    stable_softmax,
    scaled_dot_product_attention,
    MultiHeadAttention,
)
from encoder_block import (
    LayerNorm,
    gelu,
    PositionWiseFeedForward,
    TransformerEncoderBlock,
    TransformerEncoder,
)


class TestEmbeddingsAndMasks(unittest.TestCase):
    def test_token_embedding_shape_and_scaling(self):
        emb = TokenEmbedding(vocab_size=10, d_model=16, random_state=7)
        ids = np.array([[0, 3, 9], [1, 2, 4]])
        out = emb.forward(ids)
        self.assertEqual(out.shape, (2, 3, 16))
        np.testing.assert_allclose(out[0, 1], emb.weights[3] * np.sqrt(16))

    def test_token_embedding_rejects_out_of_range(self):
        emb = TokenEmbedding(vocab_size=5, d_model=8)
        with self.assertRaises(ValueError):
            emb.forward(np.array([[0, 5]]))

    def test_positional_encoding_norm_invariance_and_immutability(self):
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=32)
        norms = np.linalg.norm(pe.encoding, axis=1)
        np.testing.assert_allclose(norms, np.sqrt(8.0), atol=1e-6)

        x = np.zeros((1, 4, 16), dtype=np.float64)
        x_copy = x.copy()
        out = pe.forward(x)
        np.testing.assert_array_equal(x, x_copy)
        np.testing.assert_allclose(out[0], pe.encoding[:4])

    def test_positional_encoding_requires_even_d_model(self):
        with self.assertRaises(ValueError):
            SinusoidalPositionalEncoding(d_model=15)

    def test_causal_and_padding_masks(self):
        causal = create_causal_mask(4)
        self.assertEqual(causal.shape, (1, 1, 4, 4))
        self.assertEqual(causal[0, 0, 2, 1], 0.0)
        self.assertLess(causal[0, 0, 1, 2], -1e8)

        padding = create_padding_mask(np.array([[2, 3, 0]]), pad_id=0)
        self.assertEqual(padding.shape, (1, 1, 1, 3))
        self.assertEqual(padding[0, 0, 0, 1], 0.0)
        self.assertLess(padding[0, 0, 0, 2], -1e8)


class TestAttention(unittest.TestCase):
    def test_stable_softmax_handles_large_logits(self):
        logits = np.array([[1000.0, 1001.0, 999.0]])
        probs = stable_softmax(logits, axis=-1)
        self.assertFalse(np.any(np.isnan(probs)))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)

    def test_scaled_dot_product_attention_with_causal_mask(self):
        rng = np.random.RandomState(0)
        q = rng.randn(2, 3, 5, 8)
        k = rng.randn(2, 3, 5, 8)
        v = rng.randn(2, 3, 5, 8)
        mask = create_causal_mask(5)

        out, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        self.assertEqual(out.shape, (2, 3, 5, 8))
        self.assertEqual(weights.shape, (2, 3, 5, 5))
        np.testing.assert_allclose(np.sum(weights, axis=-1), 1.0, atol=1e-6)
        self.assertAlmostEqual(float(np.max(np.triu(weights[0, 0], k=1))), 0.0, places=8)

    def test_multi_head_attention_divisibility_check(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(d_model=30, num_heads=4)

    def test_multi_head_attention_output_shape(self):
        mha = MultiHeadAttention(d_model=32, num_heads=4, random_state=42)
        x = np.random.RandomState(1).randn(2, 7, 32)
        out, weights = mha.forward(x, x, x)
        self.assertEqual(out.shape, (2, 7, 32))
        self.assertEqual(weights.shape, (2, 4, 7, 7))


class TestEncoderBlock(unittest.TestCase):
    def test_layer_norm_statistics(self):
        ln = LayerNorm(d_model=16)
        x = np.random.RandomState(5).randn(3, 6, 16) * 4.0 + 10.0
        out = ln.forward(x)
        np.testing.assert_allclose(np.mean(out, axis=-1), 0.0, atol=1e-6)
        np.testing.assert_allclose(np.std(out, axis=-1), 1.0, atol=1e-4)

    def test_gelu_monotonic_positive(self):
        x = np.array([-3.0, 0.0, 3.0])
        y = gelu(x)
        self.assertAlmostEqual(float(y[1]), 0.0, places=7)
        self.assertGreater(float(y[2]), 2.9)
        self.assertLess(abs(float(y[0])), 0.02)

    def test_ffn_and_encoder_stack(self):
        ffn = PositionWiseFeedForward(d_model=16, d_ff=64, random_state=3)
        x = np.random.RandomState(2).randn(2, 5, 16)
        self.assertEqual(ffn.forward(x).shape, (2, 5, 16))

        encoder = TransformerEncoder(num_layers=2, d_model=16, num_heads=4, d_ff=64, random_state=9)
        encoded, attns = encoder.forward(x, mask=create_causal_mask(5))
        self.assertEqual(encoded.shape, (2, 5, 16))
        self.assertEqual(len(attns), 2)
        for attn in attns:
            self.assertEqual(attn.shape, (2, 4, 5, 5))
            np.testing.assert_allclose(np.sum(attn, axis=-1), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
