"""Regression tests for the strict-review fixes.

Covers the four targeted scenarios called out in the review:

1. Embedding-cache fingerprint must NOT collide across distinct corpora
   that flatten to the same whitespace-normalized text.
2. Negation tokens (``not``) must survive preprocessing so ``"safe"`` and
   ``"not safe"`` produce distinct rankings.
3. Empty / whitespace queries must be rejected by every search module.
4. Empty corpora and degenerate (all-stopword/punctuation) corpora must
   raise ``ValueError`` instead of silently fitting.
"""

from __future__ import annotations

import numpy as np
import pytest

from bm25_search import BM25Searcher
from hybrid_search import HybridSearcher
from keyword_search import KeywordSearcher
from preprocess import DEFAULT_STOPWORDS, preprocess, tokenize
from semantic_search import _corpus_fingerprint


# ---------------------------------------------------------------------------
# 1. Cache fingerprint: collision avoidance + per-doc length prefix
# ---------------------------------------------------------------------------

def test_fingerprint_distinguishes_doc_boundaries():
    a = ["hello world", "foo bar"]
    b = ["hello", "world foo bar"]
    assert _corpus_fingerprint(a, "m", 384) != _corpus_fingerprint(b, "m", 384)


def test_fingerprint_distinguishes_internal_whitespace():
    a = ["hello world"]
    b = ["hello  world"]
    assert _corpus_fingerprint(a, "m", 384) != _corpus_fingerprint(b, "m", 384)


def test_fingerprint_stable_for_identical_input():
    docs = ["alpha beta", "gamma"]
    assert _corpus_fingerprint(docs, "m", 384) == _corpus_fingerprint(
        docs, "m", 384
    )


def test_fingerprint_changes_with_model_or_dim():
    docs = ["alpha"]
    base = _corpus_fingerprint(docs, "m1", 384)
    assert base != _corpus_fingerprint(docs, "m2", 384)
    assert base != _corpus_fingerprint(docs, "m1", 768)


# ---------------------------------------------------------------------------
# 2. Negation: "not" must NOT be a stopword
# ---------------------------------------------------------------------------

def test_default_stopwords_keep_negation():
    assert "not" not in DEFAULT_STOPWORDS
    assert "no" not in DEFAULT_STOPWORDS


def test_preprocess_preserves_not():
    assert "not" in preprocess("the room is not safe").split()


def test_keyword_search_distinguishes_negation():
    docs = [
        "the building is safe",
        "the building is not safe",
    ]
    eng = KeywordSearcher().fit(docs)
    safe_scores = eng.score("safe")
    not_safe_scores = eng.score("not safe")
    # "not safe" should rank doc 1 (which contains 'not') above doc 0.
    assert np.argmax(not_safe_scores) == 1
    # And the two queries must produce different ranking signals.
    assert not np.allclose(safe_scores, not_safe_scores)


def test_bm25_distinguishes_negation():
    docs = [
        "the building is safe",
        "the building is not safe",
    ]
    eng = BM25Searcher().fit(docs)
    not_safe_scores = eng.score("not safe")
    assert np.argmax(not_safe_scores) == 1


# ---------------------------------------------------------------------------
# 3. Empty / invalid queries are rejected everywhere
# ---------------------------------------------------------------------------

@pytest.fixture
def fitted_keyword():
    return KeywordSearcher().fit(["alpha beta", "gamma delta"])


@pytest.fixture
def fitted_bm25():
    return BM25Searcher().fit(["alpha beta", "gamma delta"])


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_keyword_rejects_empty_query(fitted_keyword, bad):
    with pytest.raises(ValueError):
        fitted_keyword.score(bad)
    with pytest.raises(ValueError):
        fitted_keyword.top_k(bad, k=1)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_bm25_rejects_empty_query(fitted_bm25, bad):
    with pytest.raises(ValueError):
        fitted_bm25.score(bad)
    with pytest.raises(ValueError):
        fitted_bm25.top_k(bad, k=1)


def test_keyword_rejects_non_string_query(fitted_keyword):
    with pytest.raises(TypeError):
        fitted_keyword.score(123)  # type: ignore[arg-type]


def test_keyword_rejects_invalid_top_k(fitted_keyword):
    with pytest.raises(ValueError):
        fitted_keyword.top_k("alpha", k=0)
    with pytest.raises(ValueError):
        fitted_keyword.top_k("alpha", k=-3)
    with pytest.raises(TypeError):
        fitted_keyword.top_k("alpha", k="2")  # type: ignore[arg-type]


def test_hybrid_rejects_empty_query():
    eng = HybridSearcher(alpha=1.0).fit(["alpha beta", "gamma delta"])
    with pytest.raises(ValueError):
        eng.search("", top_k=1)
    with pytest.raises(ValueError):
        eng.search("   ", top_k=1)


def test_hybrid_rejects_invalid_top_k():
    eng = HybridSearcher(alpha=1.0).fit(["alpha beta", "gamma delta"])
    with pytest.raises(ValueError):
        eng.search("alpha", top_k=0)
    with pytest.raises(ValueError):
        eng.search("alpha", top_k=-1)


# ---------------------------------------------------------------------------
# 4. Empty / degenerate corpora are rejected
# ---------------------------------------------------------------------------

def test_keyword_rejects_empty_corpus():
    with pytest.raises(ValueError):
        KeywordSearcher().fit([])


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Searcher().fit([])


def test_hybrid_rejects_empty_corpus():
    with pytest.raises(ValueError):
        HybridSearcher().fit([])


def test_keyword_rejects_all_stopword_corpus():
    # All tokens are default stopwords → everything is empty after preprocessing.
    with pytest.raises(ValueError):
        KeywordSearcher().fit(["the and of", "to it is"])


def test_bm25_rejects_all_punctuation_corpus():
    with pytest.raises(ValueError):
        BM25Searcher().fit(["!!! ???", "..."])


def test_keyword_rejects_non_string_documents():
    with pytest.raises(TypeError):
        KeywordSearcher().fit(["alpha", 123])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Bonus: dedupe + score-consistency contract on SearchResult
# ---------------------------------------------------------------------------

def test_hybrid_preserves_duplicate_documents_by_default():
    eng = HybridSearcher(alpha=1.0).fit(
        ["alpha beta", "alpha beta", "gamma delta"]
    )
    results = eng.search("alpha", top_k=10)
    assert len(results) == 3
    assert [r.index for r in results if r.document == "alpha beta"] == [0, 1]
    assert [r.original_indexes for r in results if r.document == "alpha beta"] == [
        (0,),
        (1,),
    ]


def test_hybrid_optional_dedupe_exposes_mapping():
    eng = HybridSearcher(alpha=1.0, deduplicate=True).fit(
        ["alpha beta", "alpha beta", "gamma delta"]
    )
    results = eng.search("alpha", top_k=10)
    assert len(results) == 2
    assert eng.dedupe_mapping[0] == [0, 1]
    assert results[0].original_indexes == (0, 1)


def test_search_result_score_consistency():
    eng = HybridSearcher(alpha=1.0).fit(
        ["alpha beta gamma", "delta epsilon", "alpha delta"]
    )
    results = eng.search("alpha", top_k=3)
    # With alpha=1.0 and normalized=True, score must equal the normalized
    # keyword score (semantic contribution is zero-weighted).
    for r in results:
        assert abs(r.score - r.keyword_score) < 1e-9
        # Raw and normalized fields are independently exposed.
        assert hasattr(r, "keyword_score_raw")
        assert hasattr(r, "semantic_score_raw")


def test_tfidf_preserves_single_character_tokens():
    eng = KeywordSearcher().fit(["C", "R"])
    out = eng.top_k("C", k=2)
    assert out[0][0] == 0
    assert out[0][1] > out[1][1]


def test_tfidf_preserves_technical_tokens():
    docs = ["C++ systems language", "C# managed language", "x86 assembly"]
    eng = KeywordSearcher().fit(docs)
    assert eng.top_k("C++", k=1)[0][0] == 0
    assert eng.top_k("C#", k=1)[0][0] == 1
    assert eng.top_k("x86", k=1)[0][0] == 2


def test_unicode_and_programming_tokenization():
    tokens = tokenize("café naïve 北京 C++ C# F# .NET x86 v1.2.3")
    assert "café" in tokens
    assert "naïve" in tokens
    assert "北京" in tokens
    assert "c++" in tokens
    assert "c#" in tokens
    assert "f#" in tokens
    assert ".net" in tokens
    assert "x86" in tokens
    assert "v1.2.3" in tokens


@pytest.mark.parametrize(
    "searcher",
    [KeywordSearcher, BM25Searcher, HybridSearcher],
)
def test_rejects_bare_string_corpus(searcher):
    with pytest.raises(TypeError):
        searcher().fit("abc")


def test_bm25_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        BM25Searcher(k1=0)
    with pytest.raises(ValueError):
        BM25Searcher(b=1.5)


def test_hybrid_require_semantic_raises_when_unavailable():
    """Inject a SemanticSearcher whose worker factory always fails so we
    don't depend on network state (the real subprocess can succeed if the
    HF cache is warm)."""
    import semantic_search

    class _DeadWorker:
        @property
        def alive(self): return False
        def start(self, **kw): return {"ok": False, "error": "dead"}
        def encode(self, *a, **kw): raise RuntimeError("dead")
        def tokenize_lengths(self, *a, **kw): return None
        def close(self, timeout_s=5.0): pass
        def kill(self): pass

    class _Searcher(semantic_search.SemanticSearcher):
        _WORKER_FACTORY = _DeadWorker

    sem = _Searcher()
    with pytest.raises(RuntimeError, match="Semantic backend is required"):
        HybridSearcher(
            alpha=0.5,
            require_semantic=True,
            semantic_searcher=sem,
        ).fit(["alpha beta"])


def test_hybrid_rrf_fusion_returns_results():
    eng = HybridSearcher(alpha=1.0, fusion_method="rrf").fit(
        ["alpha beta", "gamma delta"]
    )
    results = eng.search("alpha", top_k=1)
    assert len(results) == 1
    assert results[0].backend_status in {"hybrid", "keyword_only_fallback"}
