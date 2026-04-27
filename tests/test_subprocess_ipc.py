"""Regression tests for the subprocess IPC blocker.

The original ``_SubprocessWorker.request()`` only applied a timeout while
waiting for the response. Sending the corpus through stdin filled the
kernel pipe buffer (POSIX 64KB / Windows ~4KB) and blocked the parent
BEFORE the timeout window opened. The fix moves corpus encoding to a
file-based IPC path (``op=encode_file``).

These tests verify:

1. The parent never sends the corpus payload through stdin/stdout — only
   tiny path-only requests cross the pipe.
2. A real subprocess that ignores requests is killed by the parent at
   the configured deadline; no zombie remains.
3. ``HybridSearcher`` forwards ``encode_timeout_s`` / ``score_timeout_s``
   to its underlying ``SemanticSearcher`` and rejects mixing them with
   an injected ``semantic_searcher``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# (1) Corpus path uses file IPC
# ---------------------------------------------------------------------------


class _RecordingWorker:
    """Captures every IPC payload the parent sends so we can assert that
    no corpus text crosses the pipe."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self._started = False
        self._closed = False
        self.max_seq_length: int | None = None

    @property
    def alive(self) -> bool:
        return self._started and not self._closed

    def start(
        self, source: str, revision: str | None,
        local_files_only: bool, timeout_s: float,
    ) -> dict[str, Any]:
        self._started = True
        self.payloads.append({"op": "load"})
        return {
            "ok": True,
            "identity": "rec",
            "dim": 4,
            "max_seq_length": None,
            "has_tokenizer": False,
        }

    def encode(
        self, texts: Sequence[str], normalize: bool,
        batch_size: int, timeout_s: float,
    ) -> np.ndarray:
        self.payloads.append({"op": "encode", "texts": list(texts)})
        return np.zeros((len(texts), 4), dtype=np.float32)

    def encode_corpus(
        self, texts: Sequence[str], normalize: bool,
        batch_size: int, timeout_s: float, tmp_dir: Any = None,
    ) -> np.ndarray:
        # The real worker never gets the texts in JSON; for the test we
        # only record the *fact* that this path was taken, not the data.
        self.payloads.append({"op": "encode_file", "n_texts": len(texts)})
        return np.zeros((len(texts), 4), dtype=np.float32)

    def tokenize_lengths(self, texts: Sequence[str], timeout_s: float):
        self.payloads.append({"op": "tokenize_lengths_file", "n_texts": len(texts)})
        return None

    def close(self, timeout_s: float = 5.0) -> None:
        self._closed = True

    def kill(self) -> None:
        self._closed = True


def test_fit_uses_file_ipc_for_corpus(monkeypatch, tmp_path: Path) -> None:
    """Corpus must go through ``encode_corpus`` (file IPC), not ``encode``."""
    import semantic_search

    holder: dict[str, _RecordingWorker] = {}

    def factory():
        w = _RecordingWorker()
        holder["w"] = w
        return w

    monkeypatch.setattr(
        semantic_search.SemanticSearcher, "_WORKER_FACTORY", factory
    )
    big_corpus = [f"document number {i} " * 200 for i in range(500)]
    s = semantic_search.SemanticSearcher().fit(big_corpus)
    ops = [p["op"] for p in holder["w"].payloads]
    assert "encode_file" in ops, f"corpus must use file IPC; saw {ops}"
    assert "encode" not in ops, (
        "corpus path MUST NOT call the bounded JSON encode() method "
        f"(saw {ops})"
    )


def test_score_uses_bounded_encode(monkeypatch, tmp_path: Path) -> None:
    """Single-query ``score()`` should still use the small JSON path."""
    import semantic_search

    holder: dict[str, _RecordingWorker] = {}

    def factory():
        w = _RecordingWorker()
        holder["w"] = w
        return w

    monkeypatch.setattr(
        semantic_search.SemanticSearcher, "_WORKER_FACTORY", factory
    )
    s = semantic_search.SemanticSearcher().fit(["a", "b", "c"])
    s.score("a query")
    ops = [p["op"] for p in holder["w"].payloads]
    assert "encode" in ops, f"score() should use bounded encode; saw {ops}"


def test_truncation_accounting_uses_file_ipc(monkeypatch) -> None:
    """Truncation accounting must not send corpus text through JSON stdin."""
    import semantic_search

    holder: dict[str, _RecordingWorker] = {}

    def factory():
        w = _RecordingWorker()
        holder["w"] = w
        return w

    monkeypatch.setattr(
        semantic_search.SemanticSearcher, "_WORKER_FACTORY", factory
    )
    docs = [f"tokenized document {i} " * 200 for i in range(500)]
    s = semantic_search.SemanticSearcher()
    s.fit(docs)
    # Force the truncation path after worker startup; the fake records
    # only an op/count pair, never the corpus body.
    s._has_tokenizer = True
    s._max_seq_length = 2
    s._count_truncated_documents(docs)
    payloads = holder["w"].payloads
    token_payloads = [p for p in payloads if p["op"] == "tokenize_lengths_file"]
    assert token_payloads, f"expected tokenize_lengths_file path; saw {payloads}"
    assert all("texts" not in p for p in token_payloads)


def test_subprocess_tokenize_lengths_uses_path_only(monkeypatch, tmp_path: Path) -> None:
    """Production ``_SubprocessWorker.tokenize_lengths`` sends only paths."""
    from semantic_search import _SubprocessWorker

    seen: dict[str, Any] = {}

    class _Stub(_SubprocessWorker):
        def request(self, payload, timeout_s):
            seen.update(payload)
            assert payload["op"] == "tokenize_lengths_file"
            assert "texts" not in payload
            output_path = Path(payload["output_path"])
            output_path.write_text(json.dumps({"lengths": [3, 4]}), encoding="utf-8")
            return {"ok": True, "n_texts": 2}

    w = _Stub()
    lengths = w.tokenize_lengths(["alpha beta gamma", "one two three four"], 1.0)
    assert lengths == [3, 4]
    assert Path(seen["input_path"]).exists() is False
    assert Path(seen["output_path"]).exists() is False


# ---------------------------------------------------------------------------
# (2) Real subprocess timeout integration test
# ---------------------------------------------------------------------------


_SLOW_LOADER_SCRIPT = textwrap.dedent(
    """
    # Pretend to be a sentence-transformer worker but never reply.
    import sys, time
    # Read whatever the parent sends and discard it; never write a response.
    for line in sys.stdin:
        time.sleep(60)
    """
).strip()


def test_real_subprocess_timeout_kills_child(tmp_path: Path) -> None:
    """A real subprocess that never responds must be killed at the
    deadline; the parent must regain control; no zombie may remain."""
    from semantic_search import _SubprocessWorker

    script = tmp_path / "slow_worker.py"
    script.write_text(_SLOW_LOADER_SCRIPT, encoding="utf-8")

    worker = _SubprocessWorker()
    # Bypass the production [-m _model_loader] command and start a Popen
    # that uses our slow script.
    worker._proc = subprocess.Popen(
        [sys.executable, "-u", str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    import threading

    worker._reader = threading.Thread(
        target=worker._read_loop, name="slow-rd", daemon=True
    )
    worker._reader.start()

    pid = worker._proc.pid
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        worker.request({"op": "load"}, timeout_s=0.3)
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0, f"timeout did not fire promptly: {elapsed:.2f}s"
    # Child must be dead.
    assert worker._proc.poll() is not None, "child still running after timeout"
    # No leaked reader thread.
    if worker._reader is not None:
        worker._reader.join(timeout=2.0)
        assert not worker._reader.is_alive(), "reader thread leaked"
    # PID confirmation: a fresh process with the same PID would be
    # statistically unlikely on this short timescale, but we cross-check
    # via Popen state which ground-truths kernel reaping.
    assert pid == worker._proc.pid


# ---------------------------------------------------------------------------
# (3) HybridSearcher exposes timeout knobs
# ---------------------------------------------------------------------------


def test_hybrid_forwards_encode_and_score_timeouts() -> None:
    from hybrid_search import HybridSearcher

    h = HybridSearcher(encode_timeout_s=12.5, score_timeout_s=2.5)
    assert h._semantic._encode_timeout_s == pytest.approx(12.5)
    assert h._semantic._score_timeout_s == pytest.approx(2.5)


def test_hybrid_rejects_mixing_injected_searcher_with_timeouts() -> None:
    from hybrid_search import HybridSearcher
    import semantic_search

    sem = semantic_search.SemanticSearcher()
    with pytest.raises(ValueError, match="cannot be combined"):
        HybridSearcher(semantic_searcher=sem, encode_timeout_s=10.0)
    with pytest.raises(ValueError, match="cannot be combined"):
        HybridSearcher(semantic_searcher=sem, score_timeout_s=5.0)


# ---------------------------------------------------------------------------
# (4) Bounded encode rejects oversized payloads (defense in depth)
# ---------------------------------------------------------------------------


def test_bounded_encode_rejects_corpus_sized_input(monkeypatch) -> None:
    """``_SubprocessWorker.encode`` is for bounded queries only. A
    misuse that hands it a corpus must fail loudly rather than block."""
    from semantic_search import _SubprocessWorker, WorkerError

    class _Stub(_SubprocessWorker):
        def request(self, payload, timeout_s):  # pragma: no cover
            raise AssertionError("stdin write should not be reached")

    w = _Stub()
    with pytest.raises(WorkerError, match="bounded"):
        w.encode(
            ["q"] * 100,
            normalize=True,
            batch_size=32,
            timeout_s=1.0,
        )


def test_bounded_encode_rejects_oversize_text(monkeypatch) -> None:
    from semantic_search import _SubprocessWorker, WorkerError

    class _Stub(_SubprocessWorker):
        def request(self, payload, timeout_s):  # pragma: no cover
            raise AssertionError("stdin write should not be reached")

    w = _Stub()
    huge = "x" * (128 * 1024)
    with pytest.raises(WorkerError, match="bounded-encode size cap"):
        w.encode([huge], normalize=True, batch_size=1, timeout_s=1.0)
