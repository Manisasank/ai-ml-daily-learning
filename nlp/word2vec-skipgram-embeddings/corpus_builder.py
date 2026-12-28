"""
Semantic Corpus Builder, Vocabulary Indexer & Negative Sampling Distribution
Prepares skip-gram (center, context) training pairs and builds the smoothed
unigram^(3/4) noise distribution for Word2Vec Skip-Gram with Negative Sampling.
"""

from collections import Counter
from typing import Dict, List, Tuple
import numpy as np


BASE_SENTENCES = [
    # Royalty & Gender cluster
    "king rules the royal palace with the crown",
    "queen rules the royal palace with the crown",
    "man and king walk in the palace",
    "woman and queen walk in the palace",
    "prince is the young royal man in the palace",
    "princess is the young royal woman in the palace",
    # Geography Capitals cluster
    "paris is the capital city of france in europe",
    "berlin is the capital city of germany in europe",
    "rome is the capital city of italy in europe",
    "madrid is the capital city of spain in europe",
    "tokyo is the capital city of japan in asia",
    "seoul is the capital city of korea in asia",
    # Machine Learning & NLP cluster
    "neural network learns weights using gradient descent",
    "deep learning trains neural network with backpropagation",
    "transformer encoder computes attention over token embeddings",
    "attention mechanism weights relevant token context vectors",
    "random forest combines decision trees with bootstrap sampling",
    "decision tree splits features using gini impurity",
]


def build_corpus(repeat: int = 25) -> List[List[str]]:
    """Build tokenized multi-sentence training corpus."""
    if repeat <= 0:
        raise ValueError(f"repeat must be positive, got {repeat}")
    return [sentence.lower().split() for _ in range(repeat) for sentence in BASE_SENTENCES]


class VocabAndSampler:
    """Builds word-to-id mappings, training pairs, and unigram^0.75 negative sampler."""

    def __init__(self, corpus: List[List[str]], min_count: int = 1) -> None:
        if not corpus:
            raise ValueError("corpus cannot be empty")

        counts = Counter(word for sent in corpus for word in sent)
        filtered = [(w, c) for w, c in counts.items() if c >= min_count]
        filtered.sort(key=lambda pair: (-pair[1], pair[0]))

        self.word_to_id: Dict[str, int] = {w: idx for idx, (w, _) in enumerate(filtered)}
        self.id_to_word: Dict[int, str] = {idx: w for w, idx in self.word_to_id.items()}
        self.word_counts = np.array([c for _, c in filtered], dtype=np.float64)
        self.vocab_size: int = len(self.word_to_id)

        # Mikolov et al. (2013) smoothed unigram distribution: P_n(w) ~ count(w)^0.75
        powered = np.power(self.word_counts, 0.75)
        self.neg_probs = powered / np.sum(powered)

        self.indexed_corpus: List[List[int]] = [
            [self.word_to_id[w] for w in sent if w in self.word_to_id]
            for sent in corpus
        ]

    def generate_skipgram_pairs(self, window_size: int = 3) -> List[Tuple[int, int]]:
        """Extract all (center_id, context_id) pairs within symmetric context window."""
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")

        pairs: List[Tuple[int, int]] = []
        for sent in self.indexed_corpus:
            n = len(sent)
            for idx, center_id in enumerate(sent):
                start = max(0, idx - window_size)
                end = min(n, idx + window_size + 1)
                for ctx_idx in range(start, end):
                    if ctx_idx != idx:
                        pairs.append((center_id, sent[ctx_idx]))
        return pairs

    def sample_negatives(
        self,
        num_samples: int,
        exclude_id: int,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Draw `num_samples` negative word IDs avoiding `exclude_id`."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")

        negatives = []
        while len(negatives) < num_samples:
            candidate = int(rng.choice(self.vocab_size, p=self.neg_probs))
            if candidate != exclude_id:
                negatives.append(candidate)
        return np.array(negatives, dtype=np.int64)


if __name__ == "__main__":
    corpus = build_corpus(repeat=10)
    sampler = VocabAndSampler(corpus)
    pairs = sampler.generate_skipgram_pairs(window_size=2)
    rng = np.random.RandomState(42)
    neg_sample = sampler.sample_negatives(5, exclude_id=0, rng=rng)

    print(f"Sentences: {len(corpus)} | Vocabulary size: {sampler.vocab_size}")
    print(f"Skip-gram training pairs (window=2): {len(pairs)}")
    print(f"Top 5 frequent words: {[sampler.id_to_word[i] for i in range(5)]}")
    print(f"Negative sample IDs : {neg_sample.tolist()} -> {[sampler.id_to_word[int(i)] for i in neg_sample]}")
