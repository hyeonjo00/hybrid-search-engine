"""TF-IDF based keyword search."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess, preprocess_documents

logger = logging.getLogger(__name__)


def _validate_query(query: object) -> str:
    if not isinstance(query, str):
        raise TypeError(f"query must be str, got {type(query).__name__}")
    if not query.strip():
        raise ValueError("query must be a non-empty string.")
    return query


def _validate_top_k(k: object, upper: int) -> int:
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError(f"top_k must be int, got {type(k).__name__}")
    if k <= 0:
        raise ValueError(f"top_k must be > 0, got {k}")
    return min(k, upper)


def _validate_documents(documents: object) -> list[str]:
    if isinstance(documents, (str, bytes)):
        raise TypeError("documents must be an iterable of strings, not a string.")
    if not isinstance(documents, Iterable):
        raise TypeError("documents must be an iterable of strings.")
    docs = list(documents)
    if not docs:
        raise ValueError("Cannot fit on an empty document list.")
    if any(not isinstance(d, str) for d in docs):
        raise TypeError("All documents must be strings.")
    return docs


def _validate_finite_scores(scores: np.ndarray, name: str = "scores") -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _argpartition_topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-``k`` scores in descending order."""
    n = scores.shape[0]
    if k >= n:
        return np.argsort(-scores)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])]


class KeywordSearcher:
    """Keyword search engine backed by TF-IDF + cosine similarity."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 1.0,
    ) -> None:
        self._vectorizer = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
        )
        self._doc_matrix = None
        self._is_fit = False
        self._n_docs: int = 0

    def fit(self, documents: Sequence[str]) -> "KeywordSearcher":
        docs = _validate_documents(documents)
        processed = preprocess_documents(docs)
        if not any(p.strip() for p in processed):
            raise ValueError(
                "Corpus is degenerate: every document is empty after "
                "preprocessing (likely all stopwords or punctuation)."
            )
        logger.info("Fitting TF-IDF vectorizer on %d documents", len(processed))
        self._doc_matrix = self._vectorizer.fit_transform(processed)
        self._is_fit = True
        self._n_docs = len(processed)
        logger.info(
            "TF-IDF vocabulary size: %d", len(self._vectorizer.vocabulary_)
        )
        return self

    def score(self, query: str) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("KeywordSearcher must be fit before scoring.")
        query = _validate_query(query)
        processed_query = preprocess(query)
        if not processed_query.strip():
            return np.zeros(self._n_docs, dtype=float)
        query_vec = self._vectorizer.transform([processed_query])
        sims = cosine_similarity(query_vec, self._doc_matrix).ravel()
        return _validate_finite_scores(sims)

    def top_k(self, query: str, k: int = 5) -> List[tuple[int, float]]:
        scores = self.score(query)
        k = _validate_top_k(k, len(scores))
        top_idx = _argpartition_topk(scores, k)
        return [(int(i), float(scores[i])) for i in top_idx]
