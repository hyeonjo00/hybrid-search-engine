# Hybrid Search Engine

A compact Python hybrid retrieval engine that combines sparse keyword search with dense semantic search. The project includes a CLI demo, a FastAPI web server, and an interactive browser UI for tuning retrieval settings.

![Hybrid Search UI](docs/screenshots/hybrid-search-ui.png)

## Documentation

- [한국어 README](README.ko.md)
- [日本語 README](README.ja.md)
- [English Technical Whitepaper](docs/whitepaper.en.md)
- [한국어 기술백서](docs/whitepaper.ko.md)

## Features

- Sparse keyword retrieval with TF-IDF or Okapi BM25.
- Dense semantic retrieval with `sentence-transformers/all-MiniLM-L6-v2`.
- Hybrid fusion with weighted score or Reciprocal Rank Fusion (RRF).
- Configurable `alpha` weighting between keyword and semantic scores.
- Semantic backend fallback to keyword-only ranking when model loading fails.
- Optional document deduplication and embedding cache safeguards.
- FastAPI API and static web UI.

## Project Layout

```text
preprocess.py        Text normalization and token preparation
keyword_search.py    TF-IDF keyword search
bm25_search.py       Okapi BM25 keyword search
semantic_search.py   Sentence-transformer semantic search and cache handling
hybrid_search.py     Hybrid ranking, fusion, fallback, and result model
main.py              CLI demo
server.py            FastAPI server and search API
static/index.html    Browser UI
tests/               Unit and integration tests
docs/                Screenshots and whitepapers
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The semantic model may be downloaded on first use unless a local cache or local model path is configured.

## Usage

Run the CLI demo:

```bash
python main.py
```

Run the FastAPI web UI:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Then open `http://127.0.0.1:8000`.

Run tests:

```bash
pytest
```

## API

`POST /api/search`

```json
{
  "query": "vector embeddings for text",
  "corpus": ["Sentence transformers produce dense vector embeddings."],
  "alpha": 0.5,
  "keyword_backend": "tfidf",
  "fusion_method": "weighted_score",
  "top_k": 5
}
```

`keyword_backend` supports `tfidf` and `bm25`. `fusion_method` supports `weighted_score` and `rrf`.
