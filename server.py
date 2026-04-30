"""FastAPI server for the hybrid search engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from hashlib import md5
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from hybrid_search import HybridSearcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

DEFAULT_CORPUS: list[str] = [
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

_engines: dict[str, HybridSearcher] = {}


def _engine_key(corpus: list[str], backend: str, fusion: str, alpha: float) -> str:
    h = md5("\n".join(corpus).encode()).hexdigest()
    return f"{h}|{backend}|{fusion}|{alpha:.4f}"


def _build_engine(
    corpus: list[str],
    backend: str,
    fusion: str,
    alpha: float,
) -> HybridSearcher:
    key = _engine_key(corpus, backend, fusion, alpha)
    if key not in _engines:
        logger.info("Building engine  backend=%s fusion=%s alpha=%.2f", backend, fusion, alpha)
        _engines[key] = HybridSearcher(
            alpha=alpha,
            keyword_backend=backend,
            fusion_method=fusion,
        ).fit(corpus)
    return _engines[key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    _build_engine(DEFAULT_CORPUS, "tfidf", "weighted_score", 0.5)
    yield


app = FastAPI(title="Hybrid Search Engine", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    corpus: list[str] = Field(default_factory=lambda: list(DEFAULT_CORPUS))
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    keyword_backend: Literal["tfidf", "bm25"] = "tfidf"
    fusion_method: Literal["weighted_score", "rrf"] = "weighted_score"
    top_k: int = Field(5, ge=1, le=20)

    @field_validator("corpus")
    @classmethod
    def corpus_not_empty(cls, v: list[str]) -> list[str]:
        docs = [d.strip() for d in v if d.strip()]
        if not docs:
            raise ValueError("corpus must contain at least one non-empty document")
        return docs


class ResultItem(BaseModel):
    rank: int
    document: str
    score: float
    keyword_score: float
    semantic_score: float
    backend_status: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/search", response_model=list[ResultItem])
def search(req: SearchRequest) -> list[ResultItem]:
    try:
        engine = _build_engine(
            req.corpus,
            req.keyword_backend,
            req.fusion_method,
            req.alpha,
        )
        results = engine.search(req.query, top_k=req.top_k)
    except Exception as exc:
        logger.error("Search failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return [
        ResultItem(
            rank=i + 1,
            document=r.document,
            score=r.score,
            keyword_score=r.keyword_score,
            semantic_score=r.semantic_score,
            backend_status=r.backend_status,
        )
        for i, r in enumerate(results)
    ]


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
