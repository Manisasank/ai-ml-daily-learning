# Word2Vec Skip-Gram with Negative Sampling (From Scratch in NumPy)

A pure-NumPy implementation of Mikolov et al.'s **Word2Vec Skip-Gram with Negative Sampling (SGNS)** architecture, including unigram$^{0.75}$ noise sampling, analytical binary log-likelihood SGD updates, cosine similarity lookup, vector analogies, and 2D PCA semantic cluster projection.

---

## 📌 Project Overview

Distributed word embeddings capture syntactic and semantic relationships directly from local co-occurrence windows without explicit labels. Rather than computing an expensive full-vocabulary softmax denominator at every step, **Negative Sampling** transforms training into binary logistic classification distinguishing true context words from $K$ noise samples.

1. **Corpus & Noise Sampler (`corpus_builder.py`):** Builds tokenized sentences, symmetric skip-gram `(center, context)` pairs, and smoothed $P_n(w) \propto \operatorname{count}(w)^{0.75}$ negative sampling probabilities.
2. **SGNS Training Engine (`skipgram_model.py`):** Learns $W_{\text{in}}$ and $W_{\text{out}}$ embedding matrices with exact analytical gradients, table-based $O(1)$ negative sampling, and linear learning rate decay.
3. **Embedding Algebra (`embedding_ops.py`):** L2-normalized cosine similarity search (`most_similar`) and vector offset analogies (`b - a + c`).
4. **Evaluation & PCA Visualizer (`evaluate_embeddings.py`, `test_word2vec.py`):** Quantifies intra- vs. inter-cluster cosine cohesion, prints a 2D PCA ASCII word map, and runs unit tests.

---

## 🏗️ Architecture

```
nlp/word2vec-skipgram-embeddings/
├── corpus_builder.py       # Skip-gram pair generator & unigram^0.75 sampler
├── skipgram_model.py       # Pure-NumPy SGNS model & analytical SGD updates
├── embedding_ops.py        # L2-normalized cosine nearest neighbors & analogies
├── evaluate_embeddings.py  # Cluster separation benchmark & 2D PCA ASCII word map
├── test_word2vec.py        # 3-test unittest verification suite
└── README.md               # Mathematical derivations and benchmarks
```

---

## 📐 Mathematical Formulations

### 1. Skip-Gram with Negative Sampling Objective
For center word vector $\mathbf{v}_w$ and positive context vector $\mathbf{u}_c$ with $K$ negative context samples $\{\mathbf{u}_{n_k}\}_{k=1}^K$:
$$\mathcal{L}_{\text{SGNS}} = -\log \sigma\left(\mathbf{u}_c^T \mathbf{v}_w\right) - \sum_{k=1}^{K} \log \sigma\left(-\mathbf{u}_{n_k}^T \mathbf{v}_w\right)$$

### 2. Analytical Gradient Updates
$$\nabla_{\mathbf{v}_w}\mathcal{L} = \left(\sigma(\mathbf{u}_c^T \mathbf{v}_w) - 1\right)\mathbf{u}_c + \sum_{k=1}^K \sigma(\mathbf{u}_{n_k}^T \mathbf{v}_w)\mathbf{u}_{n_k}$$

---

## 📊 Observed Benchmark Results (32-Dim Embeddings, 25 Epochs)

- **SGNS Loss Progression:** `2.9424` $\rightarrow$ `1.3776`
- **Intra-Cluster Cosine Similarity** *(Royalty, Capitals, ML/NLP)*: **`0.5671`**
- **Inter-Cluster Cosine Similarity:** **`-0.1149`**
- **Semantic Separation Margin:** **`+0.6820`**

| Query Word | Top-3 Nearest Neighbors |
| :--- | :--- |
| **`king`** | `man (0.95)`, `walk (0.87)`, `queen (0.84)` |
| **`paris`** | `rome (1.00)`, `berlin (1.00)`, `seoul (1.00)` |
| **`neural`** | `network (0.96)`, `trains (0.95)`, `backpropagation (0.93)` |
| **`decision`** | `combines (0.92)`, `forest (0.90)`, `random (0.90)` |

---

## 🚀 Quickstart & Usage

### 1. Run Evaluation Benchmark & 2D PCA Word Map
```bash
python nlp/word2vec-skipgram-embeddings/evaluate_embeddings.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s nlp/word2vec-skipgram-embeddings -t nlp/word2vec-skipgram-embeddings -v
```
