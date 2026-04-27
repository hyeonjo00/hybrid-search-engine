"""Text preprocessing utilities for the hybrid search engine."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Iterable, List

logger = logging.getLogger(__name__)

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "he", "her", "here", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "itself", "just", "me", "my", "of",
        "on", "or", "our", "out", "over", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "too", "under", "until",
        "up", "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours",
    }
)

# Ordered from most-specific to general. The general branch uses Unicode
# word characters so accented and CJK terms are preserved.
_TOKEN_RE = re.compile(
    r"""
    (?:
        \.net
        | [^\W\d_]\+\+
        | [^\W\d_]\#
        | v?\d+(?:\.\d+)+(?:[-_][\w]+)?
        | x\d+
        | [\w]+(?:[-_][\w]+)*
    )
    """,
    re.IGNORECASE | re.UNICODE | re.VERBOSE,
)


def normalize(text: str) -> str:
    """Unicode-normalize, lowercase, and collapse whitespace."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def tokenize(text: str) -> List[str]:
    """Split a string into Unicode-aware search tokens."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    return _TOKEN_RE.findall(normalize(text))


def remove_stopwords(
    tokens: Iterable[str],
    stopwords: Iterable[str] | None = None,
) -> List[str]:
    """Filter out stopwords from a token iterable."""
    sw = frozenset(stopwords) if stopwords is not None else DEFAULT_STOPWORDS
    return [tok for tok in tokens if tok and tok not in sw]


def preprocess(
    text: str,
    drop_stopwords: bool = True,
    stopwords: Iterable[str] | None = None,
) -> str:
    """Full preprocessing pipeline: normalize, tokenize, optional stopword drop.

    Stopword removal is configurable. Negation tokens like ``"no"`` and
    ``"not"`` are intentionally NOT in :data:`DEFAULT_STOPWORDS`, since
    removing them flips query meaning (``"safe"`` vs ``"not safe"``).
    """
    normalized = normalize(text)
    tokens = tokenize(normalized)
    if drop_stopwords:
        tokens = remove_stopwords(tokens, stopwords=stopwords)
    return " ".join(tokens)


def preprocess_documents(
    documents: Iterable[str],
    drop_stopwords: bool = True,
    stopwords: Iterable[str] | None = None,
) -> List[str]:
    """Apply :func:`preprocess` to a batch of documents."""
    docs = list(documents)
    logger.info("Preprocessing %d documents (drop_stopwords=%s)",
                len(docs), drop_stopwords)
    return [
        preprocess(doc, drop_stopwords=drop_stopwords, stopwords=stopwords)
        for doc in docs
    ]
