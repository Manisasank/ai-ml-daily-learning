# Hybrid RAG Search Engine (Okapi BM25 + Subword TF-IDF + Reciprocal Rank Fusion)

An end-to-end Information Retrieval & RAG retrieval pipeline built in Python and NumPy, combining **Okapi BM25** lexical search with **Subword Character N-Gram TF-IDF Cosine Similarity** via **Reciprocal Rank Fusion (RRF)**.

---

## 📌 Project Overview

Production Retrieval-Augmented Generation (RAG) systems rely on hybrid retrieval because sparse lexical scoring excels at exact technical acronyms (`BM25`, `L1`, `RRF`) while subword vector representations capture morphological stems (`normalizing` ↔ `normalization`). This project implements:

1. **Curated AI/ML Corpus & Tokenizer (`corpus.py`):** 12-document AI/ML knowledge base paired with 8 ground-truth relevance queries and regex tokenization.
2. **Okapi BM25 Retriever (`bm25_retriever.py`):** Inverted document frequency weighting, term-frequency saturation ($k_1 = 1.5$), and length normalization ($b = 0.75$).
3. **Subword TF-IDF Vector Retriever (`hybrid_retriever.py`):** L2-normalized word + 4-character n-gram vector space cosine ranking.
4. **Reciprocal Rank Fusion (`HybridRRFRetriever`):** Calibration-free rank merging using $1 / (k + \text{rank})$.
5. **IR Evaluation Suite (`evaluate_retrieval.py` & `test_retriever.py`):** Computes Mean Reciprocal Rank (**MRR**), **Recall@1**, **Recall@3**, and **nDCG@3** alongside 7 unit tests.

---

## 🏗️ Architecture

```
nlp/bm25-hybrid-search-engine/
├── corpus.py              # Document dataclass, tokenizer, AI/ML corpus & benchmark queries
├── bm25_retriever.py      # Okapi BM25 inverted index and relevance scorer
├── hybrid_retriever.py    # Subword TF-IDF vector retriever & Reciprocal Rank Fusion
├── evaluate_retrieval.py  # MRR, Recall@K, nDCG@K benchmark & demo CLI
├── test_retriever.py      # 7-test unittest suite
└── README.md              # Architecture guide and mathematical formulations
```

---

## 📐 Mathematical Formulations

### 1. Okapi BM25 Score
$$\operatorname{BM25}(D, Q) = \sum_{t \in Q} \operatorname{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\operatorname{avgdl}}\right)}$$

### 2. Subword TF-IDF Cosine Similarity
$$\operatorname{sim}(q, d) = \frac{\mathbf{v}_q \cdot \mathbf{v}_d}{\|\mathbf{v}_q\|_2 \|\mathbf{v}_d\|_2}$$

### 3. Reciprocal Rank Fusion (RRF)
$$\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)}, \quad (k = 60)$$

---

## 📊 Observed Benchmark Results (12 Docs, 8 Queries)

| Retriever | MRR | Recall@1 | Recall@3 | nDCG@3 |
| :--- | :---: | :---: | :---: | :---: |
| **Okapi BM25** (`k1=1.5, b=0.75`) | 1.0000 | 0.8750 | 0.9375 | 0.9516 |
| **Subword TF-IDF Cosine** (`4-gram`) | 1.0000 | 0.8750 | 0.9375 | 0.9516 |
| **Hybrid RRF (BM25 + Vector)** (`k=60`) | **1.0000** | **0.8750** | **0.9375** | **0.9516** |

---

## 🚀 Quickstart & Usage

### 1. Run Evaluation Benchmark & Demo Query
```bash
python nlp/bm25-hybrid-search-engine/evaluate_retrieval.py
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s nlp/bm25-hybrid-search-engine -t nlp/bm25-hybrid-search-engine -v
```
