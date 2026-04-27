"""Tests for preprocess module."""

from __future__ import annotations

import pytest

from preprocess import (
    normalize,
    preprocess,
    preprocess_documents,
    remove_stopwords,
    tokenize,
)


def test_normalize_lowercases_and_preserves_punctuation() -> None:
    assert normalize("Hello, World!") == "hello, world!"


def test_normalize_collapses_whitespace() -> None:
    assert normalize("  foo\t\tbar\n baz ") == "foo bar baz"


def test_normalize_empty_string() -> None:
    assert normalize("") == ""


def test_normalize_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize(123)  # type: ignore[arg-type]


def test_tokenize_alphanumeric() -> None:
    assert tokenize("Foo Bar 123, baz!") == ["foo", "bar", "123", "baz"]


def test_tokenize_empty() -> None:
    assert tokenize("") == []


def test_remove_stopwords_filters() -> None:
    tokens = ["the", "quick", "brown", "fox", "is", "here"]
    result = remove_stopwords(tokens)
    assert "the" not in result
    assert "is" not in result
    assert "here" not in result
    assert "quick" in result
    assert "brown" in result
    assert "fox" in result


def test_remove_stopwords_empty_input() -> None:
    assert remove_stopwords([]) == []


def test_preprocess_pipeline() -> None:
    out = preprocess("The cats are sleeping on the mat.")
    tokens = out.split()
    assert "the" not in tokens
    assert "are" not in tokens
    assert "cats" in tokens
    assert "sleeping" in tokens
    assert "mat" in tokens


def test_preprocess_empty_string() -> None:
    assert preprocess("") == ""


def test_preprocess_documents_preserves_order() -> None:
    docs = ["First one here.", "Second entry.", "Third line."]
    out = preprocess_documents(docs)
    assert len(out) == 3
    assert "first" in out[0]
    assert "second" in out[1]
    assert "third" in out[2]


def test_preprocess_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        preprocess(42)  # type: ignore[arg-type]
