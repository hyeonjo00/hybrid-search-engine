"""Tests for SemanticSearcher.

The parent process never constructs ``SentenceTransformer`` directly; all
model interaction goes through ``_SubprocessWorker``. These tests inject
a fake worker via ``SemanticSearcher._WORKER_FACTORY`` so unit tests run
without spawning a real subprocess.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeWorker:
    """In-memory stand-in for ``_SubprocessWorker``.

    Tracks ``encode`` calls so cache-related tests can assert hits/misses.
    Honors the ``identity``, ``dim``, ``max_seq_length``, and tokenizer
    knobs that the real worker would resolve from the loaded model.
    """

    def __init__(
        self,
        dim: int = 8,
        identity: str | None = "fake-identity",
        max_seq_length: int | None = None,
        tokenizer: Any = None,
        load_delay_s: float = 0.0,
        encode_delay_s: float = 0.0,
        load_error: str | None = None,
    ) -> None:
        self._dim = dim
        self._identity = identity
        self._max_seq_length = max_seq_length
        self._tokenizer = tokenizer
        self._load_delay_s = load_delay_s
        self._encode_delay_s = encode_delay_s
        self._load_error = load_error
        self.encode_calls: int = 0
        self.tokenize_calls: int = 0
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
        if self._load_delay_s and self._load_delay_s > timeout_s:
            time.sleep(timeout_s)
            raise TimeoutError(
                f"worker 'load' timed out after {timeout_s:.1f}s"
            )
        if self._load_delay_s:
            time.sleep(self._load_delay_s)
        if self._load_error is not None:
            return {"ok": False, "error": self._load_error}
        self._started = True
        return {
            "ok": True,
            "identity": self._identity,
            "dim": self._dim,
            "max_seq_length": self._max_seq_length,
            "has_tokenizer": self._tokenizer is not None,
        }

    def encode(
        self,
        texts: Sequence[str],
        normalize: bool,
        batch_size: int,
        timeout_s: float,
    ) -> np.ndarray:
        if self._encode_delay_s and self._encode_delay_s > timeout_s:
            time.sleep(timeout_s)
            raise TimeoutError(
                f"worker 'encode' timed out after {timeout_s:.1f}s"
            )
        if self._encode_delay_s:
            time.sleep(self._encode_delay_s)
        self.encode_calls += 1
        np.random.seed(42)
        arr = np.random.rand(len(texts), self._dim).astype(np.float32)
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
        # File-IPC is the production path; the fake reuses encode() so
        # tests can keep asserting encode_calls.
        return self.encode(texts, normalize, batch_size, timeout_s)

    def tokenize_lengths(
        self, texts: Sequence[str], timeout_s: float
    ) -> list[int] | None:
        self.tokenize_calls += 1
        if self._tokenizer is None:
            return None
        lens: list[int] = []
        for t in texts:
            enc = self._tokenizer(t)
            if isinstance(enc, dict):
                ids = enc.get("input_ids", [])
            else:
                ids = enc
            if isinstance(ids, list) and ids and isinstance(ids[0], list):
                lens.append(len(ids[0]))
            else:
                lens.append(len(ids))
        return lens

    def close(self, timeout_s: float = 5.0) -> None:
        self._closed = True

    def kill(self) -> None:
        self._closed = True


def _install_fake_worker(monkeypatch, factory):
    """Replace ``SemanticSearcher._WORKER_FACTORY`` with ``factory``."""
    import semantic_search

    monkeypatch.setattr(semantic_search.SemanticSearcher, "_WORKER_FACTORY", factory)


@pytest.fixture
def fake_worker_factory():
    """Returns (factory, holder) where ``holder['worker']`` is the live fake.

    Tests can assert ``holder['worker'].encode_calls`` etc.
    """
    holder: dict[str, _FakeWorker] = {}

    def factory_with_options(**opts):
        def make_factory():
            w = _FakeWorker(**opts)
            holder["worker"] = w
            return w
        return make_factory

    return factory_with_options, holder


# ---------------------------------------------------------------------------
# Cache lifecycle
# ---------------------------------------------------------------------------


def test_cache_hit_skips_encode(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, holder = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    s1 = SemanticSearcher(cache_dir=tmp_cache_dir)
    s1.fit(demo_docs)
    assert holder["worker"].encode_calls == 1

    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    s2 = SemanticSearcher(cache_dir=tmp_cache_dir)
    s2.fit(demo_docs)
    # cache hit: new fake worker did not encode.
    assert holder["worker"].encode_calls == 0


def test_cache_files_created(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    assert len(list(tmp_cache_dir.glob("emb_*.npz"))) == 1


def test_cache_miss_on_doc_change(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, holder = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    assert holder["worker"].encode_calls == 1

    mutated = list(demo_docs)
    mutated[0] = "A completely different document about nothing."
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    SemanticSearcher(cache_dir=tmp_cache_dir).fit(mutated)
    assert holder["worker"].encode_calls == 1


def test_no_cache_dir_no_disk_io(
    demo_docs: list[str], tmp_path: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    SemanticSearcher().fit(demo_docs)
    assert not any(tmp_path.rglob("emb_*.npz"))


def test_cache_fingerprint_differs_by_identity(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, holder = fake_worker_factory

    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    assert holder["worker"].encode_calls == 1

    _install_fake_worker(monkeypatch, factory(identity="rev-b"))
    SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    # different resolved identity -> cache miss
    assert holder["worker"].encode_calls == 1


def test_cache_uses_full_sha256_filename(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    files = list(tmp_cache_dir.glob("emb_*.npz"))
    assert len(files) == 1
    stem_hash = files[0].stem.removeprefix("emb_")
    assert len(stem_hash) == 64


def test_cache_not_written_when_identity_unresolved(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    """Identity not resolvable AND no local_model_path -> no cache write."""
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity=None))
    from semantic_search import SemanticSearcher

    SemanticSearcher(cache_dir=tmp_cache_dir, model_revision="main").fit(demo_docs)
    assert not list(tmp_cache_dir.glob("emb_*.npz"))


def test_cache_fingerprint_uses_local_model_file_content(
    tmp_path: Path,
) -> None:
    from semantic_search import _path_fingerprint

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    file_path = model_dir / "config.json"
    file_path.write_text("aaaa", encoding="utf-8")
    first = _path_fingerprint(model_dir)
    file_path.write_text("bbbb", encoding="utf-8")
    second = _path_fingerprint(model_dir)
    assert first != second


def test_cache_write_failure_does_not_break_fit(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    s = SemanticSearcher(cache_dir=tmp_cache_dir)

    def fail_write(*args, **kwargs):
        raise TimeoutError("locked")

    monkeypatch.setattr(s, "_write_cache", fail_write)
    assert s.fit(demo_docs) is s
    assert s._embeddings is not None


# ---------------------------------------------------------------------------
# Lock semantics
# ---------------------------------------------------------------------------


def test_file_lock_is_os_advisory(tmp_path: Path) -> None:
    from semantic_search import _FileLock

    lock = tmp_path / "cache.lock"
    lock.write_text("leftover-from-previous-run", encoding="utf-8")
    with _FileLock(lock, timeout_s=0.5):
        assert lock.exists()
    assert lock.exists()


def test_file_lock_serializes_writers(tmp_path: Path) -> None:
    import threading
    from semantic_search import _FileLock

    lock_path = tmp_path / "cache.lock"
    inside: list[str] = []
    overlap: list[Any] = []

    def hold(name: str) -> None:
        with _FileLock(lock_path, timeout_s=2.0):
            if inside:
                overlap.append((name, list(inside)))
            inside.append(name)
            time.sleep(0.1)
            inside.remove(name)

    t1 = threading.Thread(target=hold, args=("A",))
    t2 = threading.Thread(target=hold, args=("B",))
    t1.start(); t2.start()
    t1.join(); t2.join()
    assert overlap == [], f"locks overlapped: {overlap}"


# ---------------------------------------------------------------------------
# Worker contract
# ---------------------------------------------------------------------------


def test_strict_offline_worker_failure_raises(
    fake_worker_factory, monkeypatch
) -> None:
    """When the worker reports a load failure under ``local_files_only=True``,
    fit() must raise. No env mutation may occur."""
    factory, _ = fake_worker_factory
    _install_fake_worker(
        monkeypatch,
        factory(load_error="local_files_only=True is not supported"),
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    from semantic_search import SemanticSearcher

    s = SemanticSearcher(local_files_only=True)
    with pytest.raises(RuntimeError, match="Strict offline semantic model load failed"):
        s.fit(["alpha"])
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert "local_files_only=True is not supported" in (s.unavailable_reason or "")


def test_load_timeout_marks_unavailable(fake_worker_factory, monkeypatch) -> None:
    """A worker that exceeds the load deadline must be killed and the
    searcher must mark itself unavailable. No background thread survives."""
    factory, _ = fake_worker_factory
    _install_fake_worker(
        monkeypatch,
        factory(load_delay_s=0.5),
    )
    from semantic_search import SemanticSearcher

    s = SemanticSearcher(model_load_timeout_s=0.05)
    assert s.fit(["alpha"]) is s
    assert not s.is_available
    assert "timed out" in (s.unavailable_reason or "")


def test_encode_timeout_marks_unavailable(
    fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(
        monkeypatch,
        factory(identity="rev-a", encode_delay_s=0.5),
    )
    from semantic_search import SemanticSearcher

    s = SemanticSearcher(encode_timeout_s=0.05)
    assert s.fit(["alpha"]) is s
    assert s._embeddings is None
    assert not s.is_available


def test_truncated_docs_exposed_in_health_check(
    fake_worker_factory, monkeypatch
) -> None:
    def tokenizer(text):
        return {"input_ids": list(range(len(text.split())))}

    factory, _ = fake_worker_factory
    _install_fake_worker(
        monkeypatch,
        factory(identity="rev-a", max_seq_length=2, tokenizer=tokenizer),
    )
    from semantic_search import SemanticSearcher

    s = SemanticSearcher().fit(["one two three", "short"])
    assert s.health_check()["truncated_docs"] == 1


def test_constructor_validation(tmp_path: Path) -> None:
    from semantic_search import SemanticSearcher

    with pytest.raises(ValueError):
        SemanticSearcher(model_name="")
    with pytest.raises(ValueError):
        SemanticSearcher(batch_size=0)
    with pytest.raises(TypeError):
        SemanticSearcher(cache_dir=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemanticSearcher(local_model_path=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemanticSearcher(model_revision=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticSearcher(model_load_timeout_s=0)
    with pytest.raises(ValueError):
        SemanticSearcher(encode_timeout_s=0)


def test_health_check_reports_unavailable_when_worker_fails(
    fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(load_error="boom"))
    from semantic_search import SemanticSearcher

    s = SemanticSearcher()
    health = s.health_check()
    assert health["available"] is False
    assert health["reason"]


def test_score_before_fit_raises(fake_worker_factory, monkeypatch) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    s = SemanticSearcher()
    with pytest.raises(RuntimeError):
        s.score("anything")


def test_fit_populates_embeddings(
    demo_docs: list[str], tmp_cache_dir: Path, fake_worker_factory, monkeypatch
) -> None:
    factory, _ = fake_worker_factory
    _install_fake_worker(monkeypatch, factory(identity="rev-a"))
    from semantic_search import SemanticSearcher

    s = SemanticSearcher(cache_dir=tmp_cache_dir).fit(demo_docs)
    assert s._embeddings is not None
    assert s._embeddings.shape == (len(demo_docs), 8)


# ---------------------------------------------------------------------------
# Real model — slow / opt-in
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_model_fit_score_top_k() -> None:
    """End-to-end with the real subprocess worker.

    Requires network or a warm HF cache. Set
    ``RUN_REAL_SEMANTIC_MODEL_TESTS=1`` to opt in.

    Restores the production ``_SubprocessWorker`` factory and reloads the
    real ``sentence_transformers`` package (the test conftest installs a
    stub at session start).
    """
    if os.environ.get("RUN_REAL_SEMANTIC_MODEL_TESTS") != "1":
        pytest.skip("set RUN_REAL_SEMANTIC_MODEL_TESTS=1 to run real model tests")
    import importlib
    import sys
    import semantic_search

    sys.modules.pop("sentence_transformers", None)
    importlib.reload(semantic_search)
    semantic_search.SemanticSearcher._WORKER_FACTORY = (
        semantic_search._SubprocessWorker
    )

    docs = [
        "Python is a programming language.",
        "Cats are small mammals.",
        "Neural networks learn from data.",
    ]
    s = semantic_search.SemanticSearcher(model_load_timeout_s=120.0).fit(docs)
    try:
        scores = s.score("coding in python")
        assert scores.shape == (3,)
        out = s.top_k("coding in python", k=2)
        assert len(out) == 2
    finally:
        s.close()
