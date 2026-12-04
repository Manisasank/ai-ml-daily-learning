# Transformer Self-Attention & Encoder Block (From Scratch in NumPy)

A modular, pure-NumPy implementation of the **Transformer Encoder** architecture — including Scaled Dot-Product Attention, Multi-Head Attention, Sinusoidal Positional Encoding, Layer Normalization, GELU Feed-Forward Networks, and Causal/Padding Masking — built without deep learning frameworks.

---

## 📌 Project Overview

Introduced in *"Attention Is All You Need"* (Vaswani et al., 2017), the Transformer replaces recurrence with parallelizable self-attention mechanisms capable of modeling arbitrary-distance token dependencies. This project implements the complete forward computational pipeline from scratch:

- **Scaled Dot-Product Attention:** $\sqrt{d_k}$-scaled query-key similarity with numerically stable softmax and additive masking.
- **Multi-Head Attention:** Xavier/Glorot-initialized projections ($W_Q, W_K, W_V, W_O$) split across $h$ parallel representation subspaces.
- **Sinusoidal Positional Encoding:** Deterministic sine/cosine position embeddings preserving constant L2 norm ($\sqrt{d_{\text{model}} / 2}$).
- **Pre-LN Encoder Stack:** Residual skip connections wrapped with Layer Normalization and GELU position-wise MLPs (`d_model -> d_ff -> d_model`).
- **Attention Diagnostics & Heatmap CLI:** Computes attention entropy, contextual cosine similarity shift, and bidirectional vs. causal attention matrices.

---

## 🏗️ Architecture

```
deep-learning/transformer-self-attention/
├── embeddings.py          # TokenEmbedding, SinusoidalPositionalEncoding, causal & padding masks
├── attention.py           # stable_softmax, scaled_dot_product_attention, MultiHeadAttention
├── encoder_block.py       # LayerNorm, GELU, PositionWiseFeedForward, Pre-LN TransformerEncoder
├── visualize_attention.py # End-to-end tokenization, entropy analysis, & ASCII attention heatmap
├── test_transformer.py    # 12-test unittest verification suite
└── README.md              # Architecture guide and mathematical formulations
```

### Pre-LN Encoder Block Flow
$$\mathbf{z}_l' = \mathbf{z}_{l-1} + \operatorname{MultiHeadAttn}(\operatorname{LayerNorm}(\mathbf{z}_{l-1}))$$
$$\mathbf{z}_l = \mathbf{z}_l' + \operatorname{FFN}(\operatorname{LayerNorm}(\mathbf{z}_l'))$$

---

## 📐 Mathematical Formulations

### 1. Scaled Dot-Product Attention
$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$

### 2. Multi-Head Projection
$$\operatorname{head}_i = \operatorname{Attention}(XW_i^Q, XW_i^K, XW_i^V), \quad d_k = \frac{d_{\text{model}}}{h}$$
$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h) W^O$$

### 3. Sinusoidal Positional Encoding
$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

### 4. Layer Normalization & GELU
$$\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
$$\operatorname{GELU}(x) \approx 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \left(x + 0.044715 x^3\right)\right)\right)$$

---

## 🚀 Quickstart & Usage

### 1. Run the 12-Test Verification Suite
```bash
python -m unittest discover -s deep-learning/transformer-self-attention -t deep-learning/transformer-self-attention -v
```

### 2. Run End-to-End Encoder & Attention Heatmap Demo
```bash
python deep-learning/transformer-self-attention/visualize_attention.py
```

### 3. Run Individual Module Self-Checks
```bash
python deep-learning/transformer-self-attention/embeddings.py
python deep-learning/transformer-self-attention/attention.py
python deep-learning/transformer-self-attention/encoder_block.py
```
