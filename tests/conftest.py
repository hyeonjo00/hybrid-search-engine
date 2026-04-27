"""Shared pytest fixtures for the search engine test suite."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# Stub out sentence_transformers before any test module imports
# semantic_search, so tests run without the heavy dep. Tests that need a
# real model are marked @pytest.mark.slow and explicitly unload the stub.
def _install_sentence_transformers_stub() -> None:
    if "sentence_transformers" in sys.modules:
        return
    stub = types.ModuleType("sentence_transformers")

    class _StubSentenceTransformer:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError(
                "sentence_transformers stub: real model unavailable in this test run"
            )

    stub.SentenceTransformer = _StubSentenceTransformer  # type: ignore[attr-defined]
    sys.modules["sentence_transformers"] = stub


_install_sentence_transformers_stub()


# ---------------------------------------------------------------------------
# Default fake semantic worker — installed for every test, replaces the
# real subprocess worker so unit tests NEVER spawn a real model loader.
# Tests that explicitly assert worker behavior install their own fake on
# top via monkeypatch; real-model integration tests (slow-marked) reset
# ``_WORKER_FACTORY`` to the production class inside the test body.
# ---------------------------------------------------------------------------


class _DefaultFakeWorker:
    """Minimal fake that always succeeds with deterministic embeddings."""

    _DIM = 8

    def __init__(self) -> None:
        self._started = False
        self._closed = False

    @property
    def alive(self) -> bool:
        return self._started and not self._closed

    def start(
        self,
        source: str,
        revision: str | None,
        local_files_only: bool,
        timeout_s: float,
    ) -> dict[str, Any]:
        self._started = True
        return {
            "ok": True,
            "identity": "default-fake-identity",
            "dim": self._DIM,
            "max_seq_length": None,
            "has_tokenizer": False,
        }

    def encode(
        self,
        texts: Sequence[str],
        normalize: bool,
        batch_size: int,
        timeout_s: float,
    ) -> np.ndarray:
        np.random.seed(42)
        arr = np.random.rand(len(texts), self._DIM).astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def encode_corpus(
        self,
        texts: Sequence[str],
        normalize: bool,
        batch_size: int,
        timeout_s: float,
        tmp_dir: Any = None,
    ) -> np.ndarray:
        # File-based IPC contract is mocked; returns deterministic dummy
        # embeddings so cache logic still exercises both write and hit
        # paths.
        return self.encode(texts, normalize, batch_size, timeout_s)

    def tokenize_lengths(
        self, texts: Sequence[str], timeout_s: float
    ) -> list[int] | None:
        return None

    def close(self, timeout_s: float = 5.0) -> None:
        self._closed = True

    def kill(self) -> None:
        self._closed = True


@pytest.fixture(autouse=True)
def _autouse_default_fake_worker(request: pytest.FixtureRequest):
    """Install ``_DefaultFakeWorker`` as the worker factory for every test.

    Tests that need a real subprocess (slow-marked integration tests)
    reach in and reset ``_WORKER_FACTORY`` themselves; this fixture only
    overrides the default so naive ``HybridSearcher().fit()`` calls don't
    spawn real subprocesses during fast suites.
    """
    import semantic_search

    original = semantic_search.SemanticSearcher._WORKER_FACTORY
    semantic_search.SemanticSearcher._WORKER_FACTORY = _DefaultFakeWorker
    try:
        yield
    finally:
        semantic_search.SemanticSearcher._WORKER_FACTORY = original


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "slow: heavy embedding / model-download tests"
    )


@pytest.fixture
def demo_docs() -> List[str]:
    return [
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


@pytest.fixture
def tmp_cache_dir(tmp_path: Path) -> Path:
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache
