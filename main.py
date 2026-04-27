"""Demo entry point for the hybrid search engine."""

from __future__ import annotations

import logging
from typing import List

from hybrid_search import HybridSearcher, SearchResult


def _configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a concise format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _render(query: str, results: List[SearchResult]) -> None:
    """Pretty-print a set of search results to stdout."""
    print(f"\nQuery: {query!r}")
    print("-" * 72)
    for rank, r in enumerate(results, start=1):
        print(
            f"#{rank:>2} score={r.score:.4f} "
            f"(kw={r.keyword_score:.3f}, sem={r.semantic_score:.3f}; "
            f"raw kw={r.keyword_score_raw:.3f}, sem={r.semantic_score_raw:.3f}) "
            f"[idx={r.index}]"
        )
        print(f"      {r.document}")
    print("-" * 72)


def main() -> None:
    """Run a small demo search over a toy corpus."""
    _configure_logging()

    documents: List[str] = [
        "Python is a popular high-level programming language.",
        "Machine learning models can classify images and text.",
        "Sentence transformers produce dense vector embeddings.",
        "TF-IDF is a classic statistic for information retrieval.",
        "Cats are small, furry, domesticated mammals.",
        "Neural networks are trained using backpropagation.",
        "Search engines rank documents by relevance to a query.",
        "Cosine similarity measures the angle between two vectors.",
        "The Eiffel Tower is a wrought-iron landmark in Paris.",
        "Coffee is brewed from roasted coffee beans.",
    ]

    engine = HybridSearcher(alpha=0.5).fit(documents)

    queries = [
        "how do search engines rank results?",
        "deep learning with neural nets",
        "vector embeddings for text",
    ]

    for q in queries:
        results = engine.search(q, top_k=3)
        _render(q, results)


if __name__ == "__main__":
    main()
