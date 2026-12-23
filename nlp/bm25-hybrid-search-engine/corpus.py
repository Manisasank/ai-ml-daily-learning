"""
Curated AI/ML Technical Document Corpus & Text Tokenizer
Provides structured documents, evaluation query pairs, and regex normalization.
"""

from dataclasses import dataclass
import re
from typing import Dict, List


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "using",
    "with", "what", "when", "which", "why"
}


@dataclass(frozen=True)
class Document:
    """Immutable representation of an indexed knowledge base document."""
    doc_id: str
    title: str
    topic: str
    content: str


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Normalize text into lowercase alphanumeric tokens.

    Args:
        text: Input string.
        remove_stopwords: Whether to drop high-frequency function words.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string input, got {type(text).__name__}")

    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
    return tokens


def load_aiml_corpus() -> List[Document]:
    """Return a curated 15-document AI/ML knowledge base for retrieval benchmarking."""
    return [
        Document(
            doc_id="doc-01",
            title="Scaled Dot-Product Self-Attention",
            topic="deep-learning",
            content=(
                "Transformers compute self-attention by projecting token embeddings into "
                "query, key, and value matrices. Dividing dot products by square root of key "
                "dimension stabilizes softmax gradients during backpropagation."
            ),
        ),
        Document(
            doc_id="doc-02",
            title="Okapi BM25 Lexical Ranking",
            topic="information-retrieval",
            content=(
                "BM25 is a probabilistic sparse retrieval function extending TF-IDF with "
                "term frequency saturation parameter k1 and document length normalization "
                "parameter b to score keyword relevance accurately."
            ),
        ),
        Document(
            doc_id="doc-03",
            title="Reciprocal Rank Fusion (RRF)",
            topic="information-retrieval",
            content=(
                "Reciprocal Rank Fusion merges ranked document lists from heterogeneous "
                "retrievers like BM25 and dense vector embeddings without requiring score "
                "calibration using 1 / (k + rank)."
            ),
        ),
        Document(
            doc_id="doc-04",
            title="Gradient Descent with Momentum",
            topic="optimization",
            content=(
                "Momentum accelerates stochastic gradient descent along consistent valleys "
                "by maintaining an exponentially weighted moving average of past velocity "
                "vectors while dampening oscillations across steep dimensions."
            ),
        ),
        Document(
            doc_id="doc-05",
            title="Random Forest Bootstrap Aggregation",
            topic="machine-learning",
            content=(
                "Random Forests train ensembles of decorrelated decision trees over bootstrap "
                "resamples with random feature subsampling at every split, reducing variance "
                "and enabling built-in out-of-bag validation error estimation."
            ),
        ),
        Document(
            doc_id="doc-06",
            title="Principal Component Analysis (PCA)",
            topic="machine-learning",
            content=(
                "PCA performs linear dimensionality reduction by computing eigenvectors of "
                "the mean-centered covariance matrix and projecting high-dimensional samples "
                "onto orthogonal axes maximizing retained variance."
            ),
        ),
        Document(
            doc_id="doc-07",
            title="K-Means++ Centroid Initialization",
            topic="clustering",
            content=(
                "K-Means++ improves Lloyd clustering convergence by sampling initial cluster "
                "centers sequentially with probability proportional to squared Euclidean "
                "distance from the nearest existing centroid."
            ),
        ),
        Document(
            doc_id="doc-08",
            title="Ridge and Lasso Regularization",
            topic="machine-learning",
            content=(
                "Ridge regression applies an L2 penalty shrinking correlated weights evenly, "
                "whereas Lasso applies an L1 penalty driving uninformative coefficients to "
                "exact zero for automatic sparse feature selection."
            ),
        ),
        Document(
            doc_id="doc-09",
            title="Canny Edge Detection Pipeline",
            topic="computer-vision",
            content=(
                "Canny edge detection smooths image noise with a Gaussian kernel, computes "
                "Sobel gradient magnitudes and angles, thins ridges via non-maximum "
                "suppression, and connects contours through hysteresis thresholding."
            ),
        ),
        Document(
            doc_id="doc-10",
            title="Layer Normalization in Transformers",
            topic="deep-learning",
            content=(
                "Layer normalization standardizes hidden activations across the feature "
                "dimension per token independently of batch size, improving training "
                "stability in deep Pre-LN transformer residual blocks."
            ),
        ),
        Document(
            doc_id="doc-11",
            title="Multinomial Naive Bayes Text Classification",
            topic="nlp",
            content=(
                "Multinomial Naive Bayes classifies spam and sentiment texts by modeling "
                "word occurrence frequencies with Laplace smoothing under conditional "
                "feature independence given class priors."
            ),
        ),
        Document(
            doc_id="doc-12",
            title="Retrieval-Augmented Generation Grounding",
            topic="nlp",
            content=(
                "RAG architectures pair hybrid document retrieval with language generation "
                "so prompts include relevant external passages, reducing factual "
                "hallucinations and supporting up-to-date citations."
            ),
        ),
    ]


def load_benchmark_queries() -> List[Dict[str, object]]:
    """Return benchmark search queries paired with ground-truth relevant document IDs."""
    return [
        {"query": "how does transformer self attention scale query key dot products", "relevant": ["doc-01", "doc-10"]},
        {"query": "term frequency saturation and document length normalization in bm25", "relevant": ["doc-02"]},
        {"query": "combine sparse keyword and dense embeddings ranking without calibration", "relevant": ["doc-03", "doc-12"]},
        {"query": "reduce decision tree variance using bootstrap sampling and out of bag error", "relevant": ["doc-05"]},
        {"query": "l1 sparse feature selection vs l2 weight shrinkage regression", "relevant": ["doc-08"]},
        {"query": "non maximum suppression and hysteresis thresholding for edge contours", "relevant": ["doc-09"]},
        {"query": "laplace smoothing for spam text classification", "relevant": ["doc-11"]},
        {"query": "covariance eigenvectors dimensionality reduction maximizing variance", "relevant": ["doc-06"]},
    ]


if __name__ == "__main__":
    docs = load_aiml_corpus()
    queries = load_benchmark_queries()
    print(f"Loaded {len(docs)} documents and {len(queries)} benchmark queries.")
    sample_tokens = tokenize(f"{docs[0].title} {docs[0].content}")
    print(f"Sample tokens ({docs[0].doc_id}, count={len(sample_tokens)}): {sample_tokens[:8]}")
