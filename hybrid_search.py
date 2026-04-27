"""Hybrid search engine combining sparse keyword and dense semantic ranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Sequence

import numpy as np

from bm25_search import BM25Searcher
from keyword_search import (
    KeywordSearcher,
    _argpartition_topk,
    _validate_documents,
    _validate_finite_scores,
    _validate_query,
    _validate_top_k,
)
from semantic_search import SemanticSearcher

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """A single ranked search result."""

    index: int
    document: str
    score: float
    keyword_score: float
    semantic_score: float
    keyword_score_raw: float
    semantic_score_raw: float
    backend_status: str
    original_indexes: tuple[int, ...]


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def _rank_scores(scores: np.ndarray) -> np.ndarray:
    order = _argpartition_topk(scores, len(scores))
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    return ranks


def _rrf_scores(
    keyword_scores: np.ndarray,
    semantic_scores: np.ndarray,
    alpha: float,
    rrf_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keyword_rrf = 1.0 / (rrf_k + _rank_scores(keyword_scores))
    semantic_rrf = 1.0 / (rrf_k + _rank_scores(semantic_scores))
    final = alpha * keyword_rrf + (1.0 - alpha) * semantic_rrf
    return final, keyword_rrf, semantic_rrf


class HybridSearcher:
    """Weighted combination of keyword and semantic search."""

    def __init__(
        self,
        alpha: float = 0.5,
        keyword_searcher: KeywordSearcher | BM25Searcher | None = None,
        semantic_searcher: SemanticSearcher | None = None,
        normalize: bool = True,
        keyword_backend: Literal["tfidf", "bm25"] = "tfidf",
        require_semantic: bool = False,
        fusion_method: Literal["weighted_score", "rrf"] = "weighted_score",
        rrf_k: int = 60,
        deduplicate: bool = False,
        local_model_path: str | Path | None = None,
        local_files_only: bool = False,
        model_revision: str | None = None,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        model_load_timeout_s: float = 60.0,
        encode_timeout_s: float = 300.0,
        score_timeout_s: float = 30.0,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if fusion_method not in {"weighted_score", "rrf"}:
            raise ValueError(
                f"fusion_method must be 'weighted_score' or 'rrf', got {fusion_method!r}"
            )
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k <= 0:
            raise ValueError(f"rrf_k must be a positive int, got {rrf_k}")

        self.alpha = float(alpha)
        self.normalize = normalize
        self.require_semantic = require_semantic
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k
        self.deduplicate = deduplicate

        semantic_config_provided = (
            any(
                value is not None
                for value in (local_model_path, model_revision, cache_dir, device)
            )
            or local_files_only is not False
            or model_load_timeout_s != 60.0
            or encode_timeout_s != 300.0
            or score_timeout_s != 30.0
        )
        if semantic_searcher is not None and semantic_config_provided:
            raise ValueError(
                "semantic_searcher cannot be combined with semantic configuration "
                "parameters; configure the injected searcher directly."
            )

        if keyword_searcher is not None:
            if keyword_backend != "tfidf":
                logger.warning(
                    "keyword_searcher was injected; ignoring keyword_backend=%r",
                    keyword_backend,
                )
            self._keyword = keyword_searcher
        else:
            if keyword_backend == "tfidf":
                self._keyword = KeywordSearcher()
            elif keyword_backend == "bm25":
                self._keyword = BM25Searcher()
            else:
                raise ValueError(
                    f"keyword_backend must be 'tfidf' or 'bm25', "
                    f"got {keyword_backend!r}"
                )

        self._semantic = semantic_searcher or SemanticSearcher(
            local_model_path=local_model_path,
            local_files_only=local_files_only,
            model_revision=model_revision,
            cache_dir=cache_dir,
            device=device,
            model_load_timeout_s=model_load_timeout_s,
            encode_timeout_s=encode_timeout_s,
            score_timeout_s=score_timeout_s,
        )
        self._documents: List[str] = []
        self._original_indexes: List[int] = []
        self._dedupe_mapping: dict[int, list[int]] = {}
        self._is_fit = False
        self._semantic_ok: bool = False
        self._backend_status: str = "not_fit"

    @property
    def semantic_available(self) -> bool:
        return self._semantic_ok

    @property
    def backend_status(self) -> str:
        return self._backend_status

    @property
    def dedupe_mapping(self) -> dict[int, list[int]]:
        return {k: list(v) for k, v in self._dedupe_mapping.items()}

    def fit(self, documents: Sequence[str]) -> "HybridSearcher":
        docs = _validate_documents(documents)

        if self.deduplicate:
            seen: dict[str, int] = {}
            kept_docs: list[str] = []
            kept_indexes: list[int] = []
            mapping: dict[int, list[int]] = {}
            for original_idx, doc in enumerate(docs):
                if doc in seen:
                    mapping[seen[doc]].append(original_idx)
                    continue
                canonical_idx = len(kept_docs)
                seen[doc] = canonical_idx
                kept_docs.append(doc)
                kept_indexes.append(original_idx)
                mapping[canonical_idx] = [original_idx]
            self._documents = kept_docs
            self._original_indexes = kept_indexes
            self._dedupe_mapping = mapping
        else:
            self._documents = docs
            self._original_indexes = list(range(len(docs)))
            self._dedupe_mapping = {i: [i] for i in range(len(docs))}

        logger.info("Fitting HybridSearcher on %d documents", len(self._documents))

        self._keyword.fit(self._documents)

        try:
            self._semantic.fit(self._documents)
            self._semantic_ok = bool(
                getattr(self._semantic, "is_available", True)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Semantic fit failed (%s); falling back to keyword-only ranking.",
                exc,
            )
            self._semantic_ok = False

        if not self._semantic_ok:
            if self.require_semantic:
                reason = getattr(self._semantic, "unavailable_reason", None)
                raise RuntimeError(
                    "Semantic backend is required but unavailable. "
                    f"reason={reason or 'unknown'}"
                )
            logger.warning(
                "Semantic backend unavailable; hybrid score will use "
                "keyword scores only (alpha effectively forced to 1.0)."
            )
            self._backend_status = "keyword_only_fallback"
        else:
            self._backend_status = "hybrid"

        self._is_fit = True
        return self

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        if not self._is_fit:
            raise RuntimeError("HybridSearcher must be fit before searching.")
        query = _validate_query(query)
        top_k = _validate_top_k(top_k, len(self._documents))

        keyword_scores = _validate_finite_scores(
            self._keyword.score(query), "keyword_scores"
        )

        if self._semantic_ok:
            try:
                semantic_scores = _validate_finite_scores(
                    self._semantic.score(query), "semantic_scores"
                )
            except Exception as exc:  # noqa: BLE001
                if self.require_semantic:
                    raise RuntimeError(
                        f"Semantic scoring is required but failed: {exc}"
                    ) from exc
                logger.warning(
                    "Semantic scoring failed at query time (%s); "
                    "falling back to keyword-only.",
                    exc,
                )
                semantic_scores = np.zeros_like(keyword_scores)
                effective_alpha = 1.0
                backend_status = "keyword_only_fallback"
            else:
                effective_alpha = self.alpha
                backend_status = "hybrid"
        else:
            if self.require_semantic:
                raise RuntimeError("Semantic backend is required but unavailable.")
            semantic_scores = np.zeros_like(keyword_scores)
            effective_alpha = 1.0
            backend_status = "keyword_only_fallback"

        if self.fusion_method == "rrf":
            final_scores, k_norm, s_norm = _rrf_scores(
                keyword_scores, semantic_scores, effective_alpha, self.rrf_k
            )
        else:
            if self.normalize:
                k_norm = _min_max_normalize(keyword_scores)
                s_norm = _min_max_normalize(semantic_scores)
            else:
                k_norm, s_norm = keyword_scores, semantic_scores
            final_scores = effective_alpha * k_norm + (1.0 - effective_alpha) * s_norm

        final_scores = _validate_finite_scores(final_scores, "final_scores")
        top_idx = _argpartition_topk(final_scores, top_k)

        results: List[SearchResult] = [
            SearchResult(
                index=int(self._original_indexes[int(i)]),
                document=self._documents[int(i)],
                score=float(final_scores[i]),
                keyword_score=float(k_norm[i]),
                semantic_score=float(s_norm[i]),
                keyword_score_raw=float(keyword_scores[i]),
                semantic_score_raw=float(semantic_scores[i]),
                backend_status=backend_status,
                original_indexes=tuple(self._dedupe_mapping[int(i)]),
            )
            for i in top_idx
        ]
        logger.info(
            "Query '%s' -> returned %d results (alpha=%.2f, effective=%.2f)",
            query,
            len(results),
            self.alpha,
            effective_alpha,
        )
        return results
