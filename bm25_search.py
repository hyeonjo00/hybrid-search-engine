"""BM25 based keyword search."""

from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from keyword_search import (
    _argpartition_topk,
    _validate_documents,
    _validate_finite_scores,
    _validate_query,
    _validate_top_k,
)
from preprocess import preprocess, preprocess_documents

logger = logging.getLogger(__name__)


class BM25Searcher:
    """Keyword search engine backed by Okapi BM25."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if not isinstance(k1, (int, float)) or np.isnan(k1) or k1 <= 0:
            raise ValueError(f"k1 must be a finite number > 0, got {k1}")
        if not isinstance(b, (int, float)) or np.isnan(b) or not 0 <= b <= 1:
            raise ValueError(f"b must be a finite number in [0, 1], got {b}")
        self._k1 = float(k1)
        self._b = float(b)
        self._bm25: BM25Okapi | None = None
        self._n_docs: int = 0
        self._is_fit = False

    def fit(self, documents: Sequence[str]) -> "BM25Searcher":
        docs = _validate_documents(documents)
        processed = preprocess_documents(docs)
        tokenized: list[list[str]] = [doc.split() for doc in processed]
        if not any(tokenized):
            raise ValueError(
                "Corpus is degenerate: every document is empty after "
                "preprocessing (likely all stopwords or punctuation)."
            )
        self._n_docs = len(tokenized)
        logger.info("Fitting BM25 on %d documents (k1=%.2f, b=%.2f)",
                    self._n_docs, self._k1, self._b)
        self._bm25 = BM25Okapi(tokenized, k1=self._k1, b=self._b)
        self._is_fit = True
        return self

    def score(self, query: str) -> np.ndarray:
        if not self._is_fit or self._bm25 is None:
            raise RuntimeError("BM25Searcher must be fit before scoring.")
        query = _validate_query(query)
        processed_query = preprocess(query)
        tokens = processed_query.split()
        if not tokens:
            logger.warning("Query produced empty tokens after preprocessing.")
            return np.zeros(self._n_docs, dtype=float)
        return _validate_finite_scores(self._bm25.get_scores(tokens))

    def top_k(self, query: str, k: int = 5) -> List[tuple[int, float]]:
        scores = self.score(query)
        k = _validate_top_k(k, len(scores))
        top_idx = _argpartition_topk(scores, k)
        return [(int(i), float(scores[i])) for i in top_idx]
