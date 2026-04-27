"""Tests for HybridSearcher."""

from __future__ import annotations

import logging
from typing import List, Sequence
from unittest.mock import patch

import numpy as np
import pytest

from bm25_search import BM25Searcher
from hybrid_search import HybridSearcher, SearchResult
from keyword_search import KeywordSearcher


class _FakeSemanticSearcher:
    """Minimal stand-in for SemanticSearcher to avoid model downloads."""

    def __init__(self) -> None:
        self._n_docs = 0
        self._is_fit = False

    def fit(self, documents: Sequence[str]) -> "_FakeSemanticSearcher":
        self._n_docs = len(documents)
        self._is_fit = True
        return self

    def score(self, query: str) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("fit first")
        rng = np.random.default_rng(abs(hash(query)) % (2**32))
        return rng.random(self._n_docs)

    def top_k(self, query: str, k: int = 5) -> List[tuple[int, float]]:
        scores = self.score(query)
        k = max(1, min(k, len(scores)))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


@pytest.fixture
def fake_semantic() -> _FakeSemanticSearcher:
    return _FakeSemanticSearcher()


def test_alpha_out_of_range_low() -> None:
    with pytest.raises(ValueError):
        HybridSearcher(alpha=-0.1)


def test_alpha_out_of_range_high() -> None:
    with pytest.raises(ValueError):
        HybridSearcher(alpha=1.1)


def test_invalid_backend_raises() -> None:
    with pytest.raises(ValueError):
        HybridSearcher(keyword_backend="lucene")  # type: ignore[arg-type]


def test_default_backend_is_tfidf(fake_semantic: _FakeSemanticSearcher) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic)
    assert isinstance(engine._keyword, KeywordSearcher)


def test_bm25_backend_selected(fake_semantic: _FakeSemanticSearcher) -> None:
    engine = HybridSearcher(
        keyword_backend="bm25", semantic_searcher=fake_semantic
    )
    assert isinstance(engine._keyword, BM25Searcher)


def test_injected_keyword_searcher_ignores_backend(
    fake_semantic: _FakeSemanticSearcher, caplog: pytest.LogCaptureFixture
) -> None:
    injected = BM25Searcher()
    with caplog.at_level(logging.WARNING):
        engine = HybridSearcher(
            keyword_searcher=injected,
            keyword_backend="bm25",
            semantic_searcher=fake_semantic,
        )
    assert engine._keyword is injected


def test_injected_keyword_searcher_logs_warning_on_conflict(
    fake_semantic: _FakeSemanticSearcher, caplog: pytest.LogCaptureFixture
) -> None:
    injected = KeywordSearcher()
    with caplog.at_level(logging.WARNING):
        HybridSearcher(
            keyword_searcher=injected,
            keyword_backend="bm25",
            semantic_searcher=fake_semantic,
        )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "ignoring" in messages.lower() or "keyword_backend" in messages


def test_fit_empty_raises(fake_semantic: _FakeSemanticSearcher) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic)
    with pytest.raises(ValueError):
        engine.fit([])


def test_search_before_fit_raises(
    fake_semantic: _FakeSemanticSearcher,
) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic)
    with pytest.raises(RuntimeError):
        engine.search("query")


def test_empty_query_raises(
    demo_docs: list[str], fake_semantic: _FakeSemanticSearcher
) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic).fit(demo_docs)
    with pytest.raises(ValueError):
        engine.search("")
    with pytest.raises(ValueError):
        engine.search("   ")


def test_search_returns_search_results(
    demo_docs: list[str], fake_semantic: _FakeSemanticSearcher
) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic).fit(demo_docs)
    out = engine.search("python programming", top_k=3)
    assert len(out) == 3
    for r in out:
        assert isinstance(r, SearchResult)
        assert isinstance(r.index, int)
        assert isinstance(r.document, str)
        assert isinstance(r.score, float)
        assert isinstance(r.keyword_score, float)
        assert isinstance(r.semantic_score, float)
        assert isinstance(r.original_indexes, tuple)


def test_both_backends_return_same_shape(demo_docs: list[str]) -> None:
    fs1 = _FakeSemanticSearcher()
    fs2 = _FakeSemanticSearcher()
    tfidf_engine = HybridSearcher(
        keyword_backend="tfidf", semantic_searcher=fs1
    ).fit(demo_docs)
    bm25_engine = HybridSearcher(
        keyword_backend="bm25", semantic_searcher=fs2
    ).fit(demo_docs)
    r1 = tfidf_engine.search("python programming", top_k=3)
    r2 = bm25_engine.search("python programming", top_k=3)
    assert len(r1) == len(r2) == 3
    assert type(r1[0]) is type(r2[0])


def test_top_k_clamps(
    demo_docs: list[str], fake_semantic: _FakeSemanticSearcher
) -> None:
    engine = HybridSearcher(semantic_searcher=fake_semantic).fit(demo_docs)
    out = engine.search("python", top_k=9999)
    assert len(out) == len(demo_docs)


def test_hybrid_forwards_semantic_options(monkeypatch, tmp_path) -> None:
    calls = {}

    class _CapturedSemantic:
        def __init__(self, **kwargs) -> None:
            calls.update(kwargs)

        @property
        def is_available(self) -> bool:
            return False

        def fit(self, documents: Sequence[str]) -> "_CapturedSemantic":
            return self

    monkeypatch.setattr("hybrid_search.SemanticSearcher", _CapturedSemantic)
    HybridSearcher(
        local_model_path=tmp_path / "model",
        local_files_only=True,
        model_revision="rev-a",
        cache_dir=tmp_path / "cache",
        device="cpu",
        model_load_timeout_s=3.0,
    )
    assert calls["local_model_path"] == tmp_path / "model"
    assert calls["local_files_only"] is True
    assert calls["model_revision"] == "rev-a"
    assert calls["cache_dir"] == tmp_path / "cache"
    assert calls["device"] == "cpu"
    assert calls["model_load_timeout_s"] == 3.0


def test_hybrid_rejects_injected_semantic_with_config(
    fake_semantic: _FakeSemanticSearcher, tmp_path
) -> None:
    with pytest.raises(ValueError):
        HybridSearcher(semantic_searcher=fake_semantic, cache_dir=tmp_path)
