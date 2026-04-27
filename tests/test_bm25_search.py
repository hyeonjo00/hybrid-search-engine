"""Tests for BM25Searcher."""

from __future__ import annotations

import numpy as np
import pytest

from bm25_search import BM25Searcher


def test_fit_returns_self(demo_docs: list[str]) -> None:
    s = BM25Searcher()
    assert s.fit(demo_docs) is s


def test_score_before_fit_raises() -> None:
    s = BM25Searcher()
    with pytest.raises(RuntimeError):
        s.score("anything")


def test_top_k_before_fit_raises() -> None:
    s = BM25Searcher()
    with pytest.raises(RuntimeError):
        s.top_k("anything")


def test_score_returns_array_of_correct_length(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    scores = s.score("python programming")
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(demo_docs),)
    assert scores.dtype == float


def test_empty_query_returns_zero_scores(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    # stopwords only query yields empty tokens after preprocess
    scores = s.score("the and of")
    assert np.allclose(scores, 0.0)


def test_custom_k1_and_b_are_used(demo_docs: list[str]) -> None:
    s1 = BM25Searcher(k1=0.5, b=0.25).fit(demo_docs)
    s2 = BM25Searcher(k1=2.0, b=0.9).fit(demo_docs)
    scores1 = s1.score("python programming")
    scores2 = s2.score("python programming")
    # different parameters should produce different score distributions
    assert not np.allclose(scores1, scores2)


def test_top_k_returns_tuples(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    out = s.top_k("python language", k=3)
    assert len(out) == 3
    for idx, score in out:
        assert isinstance(idx, int)
        assert isinstance(score, float)


def test_top_k_clamps_to_corpus_size(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    out = s.top_k("python", k=9999)
    assert len(out) == len(demo_docs)


def test_top_k_rejects_non_positive(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    with pytest.raises(ValueError):
        s.top_k("python", k=0)
    with pytest.raises(ValueError):
        s.top_k("python", k=-1)


def test_top_k_sorted_descending(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    out = s.top_k("python programming", k=5)
    scores = [score for _, score in out]
    assert scores == sorted(scores, reverse=True)


def test_top_match_makes_sense(demo_docs: list[str]) -> None:
    s = BM25Searcher().fit(demo_docs)
    out = s.top_k("python programming language", k=1)
    top_idx = out[0][0]
    assert "Python" in demo_docs[top_idx]
