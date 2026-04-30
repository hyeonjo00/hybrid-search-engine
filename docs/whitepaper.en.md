# Technical Whitepaper: Hybrid Search Engine

## Abstract

This project implements a small but production-minded hybrid retrieval engine. It combines sparse lexical matching, dense semantic similarity, score normalization, rank fusion, and model fallback behavior behind a consistent Python API.

The engine is intended for experimentation, retrieval quality tuning, and lightweight application integration. It exposes both programmatic search classes and a FastAPI service with a browser UI.

## Architecture

The system is organized into five retrieval layers:

1. `preprocess.py` normalizes and tokenizes text for sparse retrieval.
2. `keyword_search.py` computes TF-IDF vectors and cosine similarity.
3. `bm25_search.py` computes Okapi BM25 scores with `rank_bm25`.
4. `semantic_search.py` delegates sentence-transformer embedding work to a subprocess-backed semantic searcher and caches corpus embeddings.
5. `hybrid_search.py` combines sparse and dense scores into final ranked `SearchResult` objects.

`server.py` wraps the engine with FastAPI. `static/index.html` provides an interactive UI for alpha tuning, backend selection, fusion selection, corpus editing, and result inspection.

## Retrieval Methods

### Sparse Search

TF-IDF is useful when exact terms, domain vocabulary, identifiers, or rare keywords matter. BM25 adds length normalization and term saturation, which can improve ranking in natural language corpora with varied document lengths.

### Dense Search

Semantic retrieval uses `sentence-transformers/all-MiniLM-L6-v2`. Documents and queries are embedded into dense vectors, then ranked by cosine similarity. This helps retrieve paraphrases and conceptually similar text even when the query and document do not share exact terms.

### Hybrid Fusion

The engine supports two fusion modes:

- `weighted_score`: min-max normalizes keyword and semantic scores, then combines them as `alpha * keyword + (1 - alpha) * semantic`.
- `rrf`: converts each backend's ranking into reciprocal-rank scores and combines them with the same alpha weighting.

`alpha = 1.0` favors keyword retrieval. `alpha = 0.0` favors semantic retrieval. Balanced settings around `0.4` to `0.6` are good starting points for mixed corpora.

## Reliability Design

The semantic backend is isolated from the parent process. Model operations are delegated to a worker process so load or encode failures can be bounded and recovered from. If semantic fitting or scoring is unavailable and `require_semantic` is false, the hybrid searcher falls back to keyword-only ranking and reports `keyword_only_fallback`.

Embedding cache identity is based on corpus and model metadata. Cached embedding files include checksums, and concurrent access is guarded by an OS-level advisory lock.

## API Contract

`HybridSearcher.fit(documents)` validates and indexes the corpus. `HybridSearcher.search(query, top_k)` returns ordered `SearchResult` values with:

- original document index
- document text
- final score
- normalized keyword score
- normalized semantic score
- raw backend scores
- backend status
- original indexes for deduplicated documents

The HTTP API mirrors this contract through `POST /api/search`.

## Operational Notes

First semantic use can be slower because the transformer model may need to load or download. In restricted environments, configure a local model path or cache directory. For deterministic offline operation, enable local-file-only behavior at the searcher level.

For quality work, evaluate multiple alpha values and compare Recall@k, MRR, and nDCG on a labeled query-document set. BM25 and RRF are often strong baselines when document length varies or when individual backend scores are hard to calibrate.

## Limitations

The project is designed for moderate in-memory corpora. It does not include an ANN vector index, sharding, persistence for user corpora, authentication, or multi-tenant storage. Those concerns should be added before deploying against large or sensitive datasets.
