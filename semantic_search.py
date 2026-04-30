"""Sentence-embedding based semantic search.

The parent process **never** constructs ``SentenceTransformer``. All model
operations are delegated to a long-lived subprocess worker
(``_model_loader.py``). The worker holds the model; the parent issues
small JSON-line control requests over stdin/stdout (``load``,
``encode``, ``encode_file``, ``tokenize_lengths_file``, ``shutdown``).
Corpus-sized payloads move through temporary files. Every request is bounded by a
deadline; on timeout, the parent kills the worker with
``Popen.kill()`` (SIGKILL / TerminateProcess) and marks the searcher
unavailable. There are no surviving threads and no half-loaded model
state in the parent.

Other production safeguards:

* No ``os.environ`` mutation. Offline is enforced **only** by passing
  ``local_files_only=True`` into the worker, which forwards it to
  ``SentenceTransformer``. Runtime env mutation is unreliable
  (``huggingface_hub`` snapshots the value at import time) and pollutes
  process state.

* Cache identity is the **resolved** model identity reported by the
  worker (HF commit hash, snapshot directory, or content hash of a local
  model dir). User-supplied ``model_revision`` is preserved as data only;
  it is never trusted as the cache key.

* Embedding cache is a single ``.npz`` (embeddings + JSON meta with
  SHA-256 over the embedding bytes). Reads verify the checksum.

* Concurrent access uses an OS-level advisory lock
  (``fcntl.flock`` POSIX, ``msvcrt.locking`` Windows). Auto-released by
  the kernel on process death; no PID files, no unlink-based reclamation.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, ClassVar, List, Sequence

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from keyword_search import (
    _argpartition_topk,
    _validate_documents,
    _validate_finite_scores,
    _validate_query,
    _validate_top_k,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
_NORMALIZE_EMBEDDINGS = True
_PREPROCESSING_CONFIG = "raw-documents-v1"
_CACHE_VERSION = 6


# ---------------------------------------------------------------------------
# Hashing / fingerprinting
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def _path_fingerprint(path: Path | None) -> str | None:
    """Content-addressed fingerprint over a file or directory tree.

    Files are hashed by SHA-256 of their bytes; relative paths are folded
    in to detect renames. Symlinks whose real target escapes ``base`` are
    skipped to prevent fingerprint pollution from outside the model dir.
    """
    if path is None:
        return None
    resolved = path.resolve()
    if not resolved.exists():
        return f"missing:{resolved}"
    if resolved.is_file():
        entries = [resolved]
        base = resolved.parent
    else:
        entries = sorted(p for p in resolved.rglob("*") if p.is_file())
        base = resolved
    base_resolved = base.resolve()
    hasher = hashlib.sha256()
    hasher.update(str(resolved).encode("utf-8"))
    for file_path in entries:
        try:
            real = file_path.resolve()
            real.relative_to(base_resolved)
        except ValueError:
            continue
        rel = str(file_path.relative_to(base)).replace("\\", "/")
        hasher.update(rel.encode("utf-8"))
        hasher.update(_sha256_file(file_path).encode("ascii"))
    return hasher.hexdigest()


def _corpus_hash(documents: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    hasher.update(len(documents).to_bytes(8, "big"))
    for doc in documents:
        encoded = doc.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    return hasher.hexdigest()


def _embedding_checksum(embeddings: np.ndarray) -> str:
    arr = np.ascontiguousarray(embeddings, dtype=np.float64)
    hasher = hashlib.sha256()
    hasher.update(arr.shape[0].to_bytes(8, "big"))
    hasher.update(arr.shape[1].to_bytes(8, "big"))
    hasher.update(b"f64\x00")
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _cache_fingerprint_from_meta(meta: dict[str, Any]) -> str:
    encoded = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _corpus_fingerprint(
    documents: Sequence[str],
    model_name: str,
    dim: int | None,
    local_model_path: str | Path | None = None,
    model_revision: str | None = None,
    resolved_model_identity: str | None = None,
    normalize_embeddings: bool = _NORMALIZE_EMBEDDINGS,
    preprocessing_config: str = _PREPROCESSING_CONFIG,
) -> str:
    """Stable fingerprint over (corpus, model identity, encoding config)."""
    local_path = Path(local_model_path) if local_model_path is not None else None
    meta = {
        "version": _CACHE_VERSION,
        "corpus_hash": _corpus_hash(documents),
        "model_name": model_name,
        "model_revision": model_revision,
        "resolved_model_identity": resolved_model_identity,
        "local_model_path": str(local_path.resolve()) if local_path is not None else None,
        "local_model_fingerprint": _path_fingerprint(local_path),
        "dim": dim,
        "normalize_embeddings": normalize_embeddings,
        "preprocessing_config": preprocessing_config,
    }
    return _cache_fingerprint_from_meta(meta)


# ---------------------------------------------------------------------------
# OS-advisory file lock (fcntl on POSIX, msvcrt on Windows)
# ---------------------------------------------------------------------------


class _FileLock:
    """OS-advisory exclusive lock on a regular file.

    The kernel releases the lock when the holding file descriptor is
    closed, which happens deterministically on ``__exit__`` and on
    process death. No PID tracking, no unlink-based reclamation. The
    lock file is intentionally never deleted.
    """

    def __init__(self, path: Path, timeout_s: float = 30.0) -> None:
        self._path = path
        self._timeout_s = timeout_s
        self._fh: io.IOBase | None = None

    def __enter__(self) -> "_FileLock":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self._path, "a+", encoding="utf-8")
        try:
            self._acquire()
        except Exception:
            self._fh.close()
            self._fh = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        if self._fh is None:
            return
        try:
            self._release()
        finally:
            self._fh.close()
            self._fh = None

    def _acquire(self) -> None:
        if os.name == "nt":
            self._acquire_windows()
        else:
            self._acquire_posix()

    def _release(self) -> None:
        assert self._fh is not None
        if os.name == "nt":
            import msvcrt

            try:
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass

    def _acquire_posix(self) -> None:
        import fcntl

        deadline = time.monotonic() + self._timeout_s
        assert self._fh is not None
        while True:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for cache lock {self._path}"
                    )
                time.sleep(0.05)

    def _acquire_windows(self) -> None:
        import msvcrt

        deadline = time.monotonic() + self._timeout_s
        assert self._fh is not None
        while True:
            try:
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for cache lock {self._path}"
                    )
                time.sleep(0.05)


# Backwards-compat alias.
_CacheLock = _FileLock


def _fsync_file_and_dir(path: Path) -> None:
    try:
        with path.open("rb") as f:
            os.fsync(f.fileno())
    except OSError:
        pass
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Subprocess worker — the ONLY path through which the model is touched.
# ---------------------------------------------------------------------------


class WorkerError(RuntimeError):
    """Worker reported a failure response or could not be reached."""


class _SubprocessWorker:
    """Long-lived JSON-line client to ``_model_loader.py``.

    The worker subprocess loads the model exactly once on ``start`` and
    then services ``encode`` / ``tokenize_lengths`` requests for the
    lifetime of this object. Every request enforces a per-call timeout
    via ``proc.kill()`` if the response does not arrive in time. The
    parent never imports or constructs ``SentenceTransformer``.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False

    @property
    def alive(self) -> bool:
        return (
            not self._closed
            and self._proc is not None
            and self._proc.poll() is None
        )

    def start(
        self,
        source: str,
        revision: str | None,
        local_files_only: bool,
        timeout_s: float,
    ) -> dict[str, Any]:
        if self._proc is not None:
            raise WorkerError("worker already started")
        cwd = str(Path(__file__).resolve().parent)
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "_model_loader"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                cwd=cwd,
            )
        except OSError as exc:
            raise WorkerError(f"failed to spawn worker: {exc}") from exc
        self._reader = threading.Thread(
            target=self._read_loop,
            name="st-worker-reader",
            daemon=True,
        )
        self._reader.start()
        try:
            return self.request(
                {
                    "op": "load",
                    "source": source,
                    "revision": revision,
                    "local_files_only": bool(local_files_only),
                },
                timeout_s=timeout_s,
            )
        except BaseException:
            self.kill()
            raise

    def request(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if self._closed:
            raise WorkerError("worker is closed")
        if self._proc is None or self._proc.poll() is not None:
            raise WorkerError("worker is not running")
        line = (json.dumps(payload) + "\n").encode("utf-8")
        with self._lock:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self.kill()
                raise WorkerError(f"worker stdin closed: {exc}") from exc
            try:
                raw = self._queue.get(timeout=max(0.001, float(timeout_s)))
            except queue.Empty:
                op = payload.get("op")
                self.kill()
                raise TimeoutError(
                    f"worker '{op}' timed out after {timeout_s:.1f}s"
                )
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise WorkerError(
                f"worker returned non-JSON: {raw!r}"
            ) from exc

    # Single-query encoding: payload is bounded (one short string), so
    # JSON-over-pipe is safe. Used by ``score()``.
    _SINGLE_QUERY_TEXT_LIMIT = 64 * 1024  # 64KB safety cap on a single query

    def encode(
        self,
        texts: Sequence[str],
        normalize: bool,
        batch_size: int,
        timeout_s: float,
    ) -> np.ndarray:
        if len(texts) > 4:
            raise WorkerError(
                "encode() is for bounded single/few-query payloads; use "
                "encode_corpus() for corpora to avoid pipe-buffer blocking."
            )
        for t in texts:
            if not isinstance(t, str):
                raise WorkerError("encode() texts must be strings")
            if len(t.encode("utf-8")) > self._SINGLE_QUERY_TEXT_LIMIT:
                raise WorkerError(
                    "single text exceeds bounded-encode size cap "
                    f"({self._SINGLE_QUERY_TEXT_LIMIT} bytes); use encode_corpus()"
                )
        result = self.request(
            {
                "op": "encode",
                "texts": list(texts),
                "normalize": bool(normalize),
                "batch_size": int(batch_size),
            },
            timeout_s=timeout_s,
        )
        if not result.get("ok"):
            raise WorkerError(result.get("error", "encode failed"))
        try:
            raw = base64.b64decode(result["embeddings_b64"])
            dtype = np.dtype(result["dtype"])
            shape = tuple(int(x) for x in result["shape"])
        except (KeyError, ValueError, TypeError) as exc:
            raise WorkerError(f"bad encode response: {exc}") from exc
        arr = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        return arr

    def encode_corpus(
        self,
        texts: Sequence[str],
        normalize: bool,
        batch_size: int,
        timeout_s: float,
        tmp_dir: Path | None = None,
    ) -> np.ndarray:
        """Encode an arbitrarily large corpus via file-based IPC.

        The parent writes the corpus to a temporary JSONL file, sends the
        worker a SMALL JSON request (``op=encode_file`` with paths only),
        the worker reads the file, encodes, writes ``.npy``, and replies
        with metadata. Embedding bytes never traverse the stdin/stdout
        pipe, so the per-call timeout fully covers the operation without
        risk of pipe-buffer blocking.

        Temp files are unconditionally removed in ``finally``.
        """
        if not texts:
            raise WorkerError("encode_corpus called with empty texts")
        for t in texts:
            if not isinstance(t, str):
                raise WorkerError("encode_corpus texts must be strings")
        base = Path(tmp_dir) if tmp_dir is not None else Path(tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        in_fd: int | None = None
        out_fd: int | None = None
        in_path: str | None = None
        out_path: str | None = None
        try:
            in_fd, in_path = tempfile.mkstemp(
                prefix="st-encode-in-", suffix=".jsonl", dir=str(base)
            )
            out_fd, out_path = tempfile.mkstemp(
                prefix="st-encode-out-", suffix=".npy", dir=str(base)
            )
            # We only need the path for output; close the FD so the worker can write.
            os.close(out_fd)
            out_fd = None
            with os.fdopen(in_fd, "w", encoding="utf-8") as fh:
                in_fd = None
                for t in texts:
                    fh.write(json.dumps(t, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            result = self.request(
                {
                    "op": "encode_file",
                    "input_path": in_path,
                    "output_path": out_path,
                    "normalize": bool(normalize),
                    "batch_size": int(batch_size),
                },
                timeout_s=timeout_s,
            )
            if not result.get("ok"):
                raise WorkerError(result.get("error", "encode_file failed"))
            n_texts = result.get("n_texts")
            if n_texts is not None and int(n_texts) != len(texts):
                raise WorkerError(
                    f"worker n_texts mismatch: sent {len(texts)}, got {n_texts}"
                )
            try:
                arr = np.load(out_path, allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise WorkerError(f"failed to load worker output: {exc}") from exc
            return np.array(arr, copy=True)
        finally:
            for path in (in_path, out_path):
                if path is not None:
                    with contextlib.suppress(OSError):
                        Path(path).unlink()
            for fd in (in_fd, out_fd):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)

    def tokenize_lengths(
        self, texts: Sequence[str], timeout_s: float
    ) -> list[int] | None:
        """Tokenize a corpus through file IPC.

        The previous JSON-over-stdin path could block the parent before
        timeout handling started. This method mirrors ``encode_corpus``:
        corpus text goes to JSONL, the worker receives only paths/options,
        and token lengths come back through a temporary JSON file.
        """
        if not texts:
            return []
        for t in texts:
            if not isinstance(t, str):
                raise WorkerError("tokenize_lengths texts must be strings")
        base = Path(tempfile.gettempdir())
        in_fd: int | None = None
        out_fd: int | None = None
        in_path: str | None = None
        out_path: str | None = None
        try:
            in_fd, in_path = tempfile.mkstemp(
                prefix="st-tokenize-in-", suffix=".jsonl", dir=str(base)
            )
            out_fd, out_path = tempfile.mkstemp(
                prefix="st-tokenize-out-", suffix=".json", dir=str(base)
            )
            os.close(out_fd)
            out_fd = None
            with os.fdopen(in_fd, "w", encoding="utf-8") as fh:
                in_fd = None
                for t in texts:
                    fh.write(json.dumps(t, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            result = self.request(
                {
                    "op": "tokenize_lengths_file",
                    "input_path": in_path,
                    "output_path": out_path,
                },
                timeout_s=timeout_s,
            )
            if not result.get("ok"):
                return None
            n_texts = result.get("n_texts")
            if n_texts is not None and int(n_texts) != len(texts):
                raise WorkerError(
                    f"worker n_texts mismatch: sent {len(texts)}, got {n_texts}"
                )
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                raise WorkerError(f"failed to load tokenize output: {exc}") from exc
            lengths = payload.get("lengths") if isinstance(payload, dict) else None
            if not isinstance(lengths, list):
                return None
            if len(lengths) != len(texts):
                raise WorkerError(
                    f"token length count mismatch: sent {len(texts)}, got {len(lengths)}"
                )
            try:
                return [int(x) for x in lengths]
            except (TypeError, ValueError) as exc:
                raise WorkerError(f"bad token length value: {exc}") from exc
        finally:
            for path in (in_path, out_path):
                if path is not None:
                    with contextlib.suppress(OSError):
                        Path(path).unlink()
            for fd in (in_fd, out_fd):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)

    def close(self, timeout_s: float = 5.0) -> None:
        if self._closed or self._proc is None:
            self._closed = True
            return
        if self._proc.poll() is None:
            try:
                with self._lock:
                    assert self._proc.stdin is not None
                    self._proc.stdin.write(b'{"op":"shutdown"}\n')
                    self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                self._proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.kill()
        self._closed = True
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=2.0)

    def kill(self) -> None:
        self._closed = True
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
        finally:
            for stream in (
                getattr(self._proc, "stdin", None),
                getattr(self._proc, "stdout", None),
                getattr(self._proc, "stderr", None),
            ):
                with contextlib.suppress(Exception):
                    if stream is not None:
                        stream.close()
            if self._reader is not None and self._reader.is_alive():
                self._reader.join(timeout=2.0)

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    return
                self._queue.put(line)
        except Exception:  # noqa: BLE001
            return


# ---------------------------------------------------------------------------
# SemanticSearcher
# ---------------------------------------------------------------------------


class SemanticSearcher:
    """Semantic search engine backed by a subprocess-isolated model worker.

    The parent process never holds a ``SentenceTransformer`` instance.
    Every model interaction is a JSON-line request to the worker with a
    deadline; on timeout the worker is killed.
    """

    # Override in tests to inject an in-process fake worker. Production
    # MUST keep this as ``_SubprocessWorker``.
    _WORKER_FACTORY: ClassVar[Any] = _SubprocessWorker

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
        device: str | None = None,
        cache_dir: str | Path | None = None,
        local_model_path: str | Path | None = None,
        local_files_only: bool = False,
        model_revision: str | None = None,
        model_load_timeout_s: float = 60.0,
        encode_timeout_s: float = 300.0,
        score_timeout_s: float = 30.0,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError(f"batch_size must be a positive int, got {batch_size}")
        if cache_dir is not None and not isinstance(cache_dir, (str, Path)):
            raise TypeError("cache_dir must be a path-like value.")
        if local_model_path is not None and not isinstance(
            local_model_path, (str, Path)
        ):
            raise TypeError("local_model_path must be a path-like value.")
        if model_revision is not None and not isinstance(model_revision, str):
            raise TypeError("model_revision must be a string or None.")
        if model_load_timeout_s <= 0:
            raise ValueError("model_load_timeout_s must be > 0.")
        if encode_timeout_s <= 0:
            raise ValueError("encode_timeout_s must be > 0.")
        if score_timeout_s <= 0:
            raise ValueError("score_timeout_s must be > 0.")

        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device  # accepted for API compat; the worker chooses
        self._local_model_path = (
            Path(local_model_path) if local_model_path else None
        )
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir else None
        self._local_files_only = bool(local_files_only)
        self._model_revision = model_revision
        self._model_load_timeout_s = float(model_load_timeout_s)
        self._encode_timeout_s = float(encode_timeout_s)
        self._score_timeout_s = float(score_timeout_s)

        self._worker: _SubprocessWorker | None = None
        self._embeddings: np.ndarray | None = None
        self._n_docs: int = 0
        self._truncated_docs: int = 0
        self._unavailable: bool = False
        self._unavailable_reason: str | None = None

        self._resolved_model_identity: str | None = None
        self._dim: int | None = None
        self._max_seq_length: int | None = None
        self._has_tokenizer: bool = False

        self._load_lock = threading.Lock()

    # -- properties / health ------------------------------------------------

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    @property
    def is_available(self) -> bool:
        if self._unavailable:
            return False
        if self._worker is not None and self._worker.alive:
            return True
        try:
            self._ensure_worker()
            return True
        except Exception as exc:  # noqa: BLE001
            self._mark_unavailable(str(exc))
            return False

    def health_check(self) -> dict[str, Any]:
        available = self.is_available
        return {
            "available": available,
            "reason": None if available else self._unavailable_reason,
            "model_name": self._model_name,
            "model_revision": self._model_revision,
            "resolved_model_identity": self._resolved_model_identity,
            "source": self._effective_model_source(),
            "local_files_only": self._local_files_only,
            "truncated_docs": self._truncated_docs,
        }

    # -- internals ----------------------------------------------------------

    def _mark_unavailable(self, reason: str) -> None:
        self._unavailable = True
        self._unavailable_reason = reason
        logger.warning("SemanticSearcher unavailable; reason=%s", reason)

    def _effective_model_source(self) -> str:
        if self._local_model_path is not None:
            return str(self._local_model_path.resolve())
        return self._model_name

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.alive:
            return
        with self._load_lock:
            if self._worker is not None and self._worker.alive:
                return
            if self._unavailable:
                raise RuntimeError(
                    f"SemanticSearcher unavailable: {self._unavailable_reason}"
                )
            source = self._effective_model_source()
            logger.info("Spawning model worker for: %s", source)
            # Look up via the class to bypass the descriptor protocol — we
            # want to invoke the bare callable, not a bound method, when
            # tests monkey-patch ``_WORKER_FACTORY`` with a plain function.
            factory = type(self).__dict__.get("_WORKER_FACTORY")
            if factory is None:
                for klass in type(self).__mro__:
                    factory = klass.__dict__.get("_WORKER_FACTORY")
                    if factory is not None:
                        break
            worker = factory()
            try:
                info = worker.start(
                    source=source,
                    revision=self._model_revision,
                    local_files_only=self._local_files_only,
                    timeout_s=self._model_load_timeout_s,
                )
            except TimeoutError as exc:
                worker.kill()
                self._mark_unavailable(str(exc))
                raise
            except Exception as exc:  # noqa: BLE001
                worker.kill()
                self._mark_unavailable(
                    f"worker start failed; source={source}; error={exc}"
                )
                raise
            if not info.get("ok"):
                worker.kill()
                err = info.get("error", "unknown error")
                self._mark_unavailable(f"worker load failed: {err}")
                raise RuntimeError(self._unavailable_reason)
            self._resolved_model_identity = (
                info.get("identity")
                or _path_fingerprint(self._local_model_path)
            )
            self._dim = info.get("dim")
            max_seq = info.get("max_seq_length")
            self._max_seq_length = (
                int(max_seq)
                if isinstance(max_seq, int) and max_seq > 0
                else None
            )
            self._has_tokenizer = bool(info.get("has_tokenizer"))
            self._worker = worker

    def close(self) -> None:
        """Terminate the worker subprocess. Idempotent."""
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- cache --------------------------------------------------------------

    def _cache_identity(self) -> str | None:
        if self._resolved_model_identity is not None:
            return self._resolved_model_identity
        if self._local_model_path is not None:
            return _path_fingerprint(self._local_model_path)
        return None

    def _cache_allowed(self) -> bool:
        return self._cache_identity() is not None

    def _cache_meta(self, documents: Sequence[str], dim: int | None) -> dict[str, Any]:
        local_path = (
            self._local_model_path.resolve() if self._local_model_path else None
        )
        return {
            "version": _CACHE_VERSION,
            "corpus_hash": _corpus_hash(documents),
            "model_name": self._model_name,
            "model_revision": self._model_revision,
            "resolved_model_identity": self._resolved_model_identity,
            "local_model_path": str(local_path) if local_path is not None else None,
            "local_model_fingerprint": _path_fingerprint(local_path),
            "dim": dim,
            "normalize_embeddings": _NORMALIZE_EMBEDDINGS,
            "preprocessing_config": _PREPROCESSING_CONFIG,
            "n_docs": len(documents),
        }

    def _cache_path(self, fingerprint: str) -> Path:
        assert self._cache_dir is not None
        return self._cache_dir / f"emb_{fingerprint}.npz"

    def _lock_path(self, fingerprint: str) -> Path:
        assert self._cache_dir is not None
        return self._cache_dir / f"emb_{fingerprint}.lock"

    def _validate_embeddings(
        self,
        embeddings: object,
        n_docs: int,
        dim: int | None,
        name: str = "embeddings",
    ) -> np.ndarray:
        arr = np.asarray(embeddings)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")
        if arr.shape[0] != n_docs:
            raise ValueError(
                f"{name} row count mismatch: expected {n_docs}, got {arr.shape[0]}"
            )
        if dim is not None and arr.shape[1] != dim:
            raise ValueError(
                f"{name} dimension mismatch: expected {dim}, got {arr.shape[1]}"
            )
        if not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"{name} must have a numeric dtype.")
        arr = arr.astype(float, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    def _try_load_cache(
        self,
        fingerprint: str,
        expected_meta: dict[str, Any],
    ) -> np.ndarray | None:
        if self._cache_dir is None or not self._cache_allowed():
            return None
        cache_path = self._cache_path(fingerprint)
        if not cache_path.exists():
            return None
        lock_path = self._lock_path(fingerprint)
        try:
            with _FileLock(lock_path, timeout_s=self._model_load_timeout_s):
                with np.load(cache_path, allow_pickle=False) as data:
                    meta = json.loads(str(data["meta_json"].item()))
                    arr = np.array(data["embeddings"], copy=True)
        except (OSError, ValueError, json.JSONDecodeError, KeyError) as exc:
            logger.warning("Failed to load embedding cache (%s); recomputing.", exc)
            return None
        except TimeoutError as exc:
            logger.warning("Cache lock timeout on read (%s); recomputing.", exc)
            return None
        if meta.get("fingerprint") != fingerprint:
            return None
        for key, value in expected_meta.items():
            if meta.get(key) != value:
                return None
        try:
            arr = self._validate_embeddings(
                arr,
                int(expected_meta["n_docs"]),
                expected_meta["dim"],
                "cached embeddings",
            )
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid embedding cache (%s); recomputing.", exc)
            return None
        expected_checksum = meta.get("embeddings_sha256")
        if not expected_checksum:
            logger.warning("Cache missing embeddings checksum; recomputing.")
            return None
        actual_checksum = _embedding_checksum(arr)
        if actual_checksum != expected_checksum:
            logger.warning(
                "Cache embedding checksum mismatch (expected %s, got %s); "
                "recomputing.", expected_checksum, actual_checksum,
            )
            return None
        return arr

    def _write_cache(
        self,
        fingerprint: str,
        meta: dict[str, Any],
        embeddings: np.ndarray,
    ) -> None:
        if self._cache_dir is None:
            return
        if not self._cache_allowed():
            logger.warning(
                "Embedding cache write skipped: model identity could not be "
                "resolved by the worker."
            )
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(fingerprint)
        lock_path = self._lock_path(fingerprint)
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        complete_meta = dict(meta)
        complete_meta["fingerprint"] = fingerprint
        complete_meta["embeddings_sha256"] = _embedding_checksum(embeddings)
        with _FileLock(lock_path, timeout_s=self._model_load_timeout_s):
            try:
                with tmp_path.open("wb") as f:
                    np.savez_compressed(
                        f,
                        embeddings=embeddings,
                        meta_json=json.dumps(complete_meta, sort_keys=True),
                    )
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, cache_path)
                _fsync_file_and_dir(cache_path)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise
        logger.info("Wrote embedding cache: %s", cache_path)

    # -- truncation accounting ---------------------------------------------

    def _count_truncated_documents(self, documents: Sequence[str]) -> int:
        if (
            self._worker is None
            or not self._has_tokenizer
            or self._max_seq_length is None
        ):
            return 0
        try:
            lengths = self._worker.tokenize_lengths(
                documents, timeout_s=self._encode_timeout_s
            )
        except (TimeoutError, WorkerError) as exc:
            logger.warning(
                "Truncation accounting failed via worker (%s); skipping.", exc
            )
            return 0
        if lengths is None:
            return 0
        return sum(1 for ln in lengths if ln > self._max_seq_length)

    # -- public API ---------------------------------------------------------

    def fit(self, documents: Sequence[str]) -> "SemanticSearcher":
        docs = _validate_documents(documents)
        self._n_docs = len(docs)

        try:
            self._ensure_worker()
        except Exception as exc:  # noqa: BLE001
            self._embeddings = None
            if self._local_files_only:
                raise RuntimeError(
                    f"Strict offline semantic model load failed: {exc}"
                ) from exc
            return self

        self._truncated_docs = self._count_truncated_documents(docs)
        if self._truncated_docs:
            logger.warning(
                "%d document(s) exceed the model max sequence length and "
                "may be truncated.", self._truncated_docs,
            )

        meta = self._cache_meta(docs, self._dim)
        fingerprint = _cache_fingerprint_from_meta(meta)

        cached = self._try_load_cache(fingerprint, meta)
        if cached is not None:
            self._embeddings = cached
            return self

        logger.info("Encoding %d documents via worker (file IPC)", len(docs))
        try:
            assert self._worker is not None
            embeddings = self._worker.encode_corpus(
                docs,
                normalize=_NORMALIZE_EMBEDDINGS,
                batch_size=self._batch_size,
                timeout_s=self._encode_timeout_s,
                tmp_dir=self._cache_dir,
            )
            self._embeddings = self._validate_embeddings(
                embeddings, len(docs), self._dim, "document embeddings"
            )
        except TimeoutError as exc:
            self._mark_unavailable(f"encode timed out: {exc}")
            self._embeddings = None
            return self
        except Exception as exc:  # noqa: BLE001
            self._mark_unavailable(f"encode failed: {exc}")
            self._embeddings = None
            return self

        try:
            self._write_cache(fingerprint, meta, self._embeddings)
        except TimeoutError as exc:
            logger.warning("Embedding cache write skipped after lock timeout: %s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding cache write failed; continuing without cache: %s", exc)

        return self

    def score(self, query: str) -> np.ndarray:
        query = _validate_query(query)
        if self._embeddings is None or self._unavailable:
            raise RuntimeError("SemanticSearcher is unavailable or has not been fit.")
        try:
            self._ensure_worker()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Semantic model unavailable: {exc}") from exc
        assert self._worker is not None
        try:
            query_vec = self._worker.encode(
                [query],
                normalize=_NORMALIZE_EMBEDDINGS,
                batch_size=1,
                timeout_s=self._score_timeout_s,
            )
        except TimeoutError as exc:
            self._mark_unavailable(str(exc))
            raise RuntimeError(f"Semantic query timed out: {exc}") from exc
        except WorkerError as exc:
            self._mark_unavailable(str(exc))
            raise RuntimeError(f"Semantic worker error: {exc}") from exc
        query_arr = self._validate_embeddings(
            query_vec, 1, self._embeddings.shape[1], "query embedding",
        )
        sims = cosine_similarity(query_arr, self._embeddings).ravel()
        return _validate_finite_scores(sims)

    def top_k(self, query: str, k: int = 5) -> List[tuple[int, float]]:
        scores = self.score(query)
        k = _validate_top_k(k, len(scores))
        top_idx = _argpartition_topk(scores, k)
        return [(int(i), float(scores[i])) for i in top_idx]
