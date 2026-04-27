"""Long-lived sentence-transformer worker subprocess.

Run as:
    python -u -m _model_loader

Protocol: line-delimited JSON on stdin/stdout. Each request line is one
JSON object; each response line is one JSON object. The parent process
holds the only reference to this worker and is responsible for killing it
on timeout. Stderr is reserved for diagnostics; the parent does not parse
it.

Operations:

    {"op": "load", "source": "...", "revision": ... | null,
     "local_files_only": bool}
        -> {"ok": true,
            "identity": "<sha or null>",
            "dim": <int|null>,
            "max_seq_length": <int|null>,
            "has_tokenizer": bool}
        -> {"ok": false, "error": "<msg>"}

    {"op": "encode", "texts": [...], "normalize": bool, "batch_size": int}
        -> {"ok": true,
            "embeddings_b64": "<base64 of contiguous bytes>",
            "dtype": "<numpy dtype name>",
            "shape": [n, d]}
        -> {"ok": false, "error": "<msg>"}

    {"op": "tokenize_lengths_file", "input_path": "...",
     "output_path": "..."}
        -> {"ok": true, "output_path": "...", "n_texts": int}
        -> {"ok": false, "error": "<msg>"}

    {"op": "shutdown"}
        -> {"ok": true}     (process exits after writing this)

The worker NEVER reads model files outside the request flow. It does NOT
trust the parent's identity claims; identity is resolved here, in the
process that actually loaded the weights.

This module imports nothing from the search-engine package. The parent
may freely refactor its internals without breaking the worker contract.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


_MODEL: Any = None
_MODEL_MAX_SEQ_LENGTH: int | None = None


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _resolve_identity_from_model(model: Any, source: str) -> str | None:
    """Stable identity for ``model`` or None if it cannot be resolved.

    Order:
        1. ``config._commit_hash`` on any inner module (transformers >=4.20).
        2. HF cache layout ``.../snapshots/<sha>/...`` extracted from the
           module's ``config._name_or_path``.
        3. Content hash of ``source`` if it is an existing local directory.
    """
    candidates: list[str] = []
    modules = getattr(model, "_modules", None) or {}
    for module in modules.values():
        config = getattr(module, "config", None)
        if config is None:
            inner = getattr(module, "auto_model", None)
            if inner is not None:
                config = getattr(inner, "config", None)
        if config is None:
            continue
        commit = getattr(config, "_commit_hash", None)
        if commit:
            candidates.append(f"commit:{commit}")
            break
        name_or_path = (
            getattr(config, "_name_or_path", None)
            or getattr(config, "name_or_path", None)
        )
        if name_or_path:
            parts = Path(str(name_or_path)).parts
            if "snapshots" in parts:
                idx = parts.index("snapshots")
                if idx + 1 < len(parts):
                    candidates.append(f"snapshot:{parts[idx + 1]}")
                    break

    if not candidates and source:
        p = Path(source)
        if p.is_dir():
            h = hashlib.sha256()
            for fp in sorted(p.rglob("*")):
                if not fp.is_file():
                    continue
                rel = str(fp.relative_to(p)).replace("\\", "/")
                h.update(rel.encode("utf-8"))
                h.update(b"\x00")
                with fp.open("rb") as fh:
                    while True:
                        chunk = fh.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
            candidates.append(f"dir:{h.hexdigest()}")

    if not candidates:
        return None
    h = hashlib.sha256()
    for c in candidates:
        h.update(c.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _resolve_dim(model: Any) -> int | None:
    for getter_name in (
        "get_embedding_dimension",
        "get_sentence_embedding_dimension",
    ):
        fn = getattr(model, getter_name, None)
        if fn is None:
            continue
        try:
            value = fn()
        except Exception:  # noqa: BLE001
            continue
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _op_load(req: dict[str, Any]) -> dict[str, Any]:
    global _MODEL, _MODEL_MAX_SEQ_LENGTH
    source = req.get("source")
    revision = req.get("revision")
    local_files_only = bool(req.get("local_files_only", False))
    if not isinstance(source, str) or not source:
        return {"ok": False, "error": "source is required"}
    try:
        from sentence_transformers import SentenceTransformer  # noqa: WPS433
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"import failed: {exc}"}

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True

    try:
        model = SentenceTransformer(source, **kwargs)
    except TypeError as exc:
        if local_files_only or revision is not None:
            return {
                "ok": False,
                "error": (
                    "sentence-transformers does not accept the requested "
                    f"kwargs (revision={revision!r}, "
                    f"local_files_only={local_files_only}); refusing to "
                    f"silently fall back. underlying: {exc}"
                ),
            }
        try:
            model = SentenceTransformer(source)
        except Exception as exc2:  # noqa: BLE001
            return {"ok": False, "error": f"load failed: {exc2}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"load failed: {exc}"}

    _MODEL = model
    max_seq = getattr(model, "max_seq_length", None)
    _MODEL_MAX_SEQ_LENGTH = (
        int(max_seq) if isinstance(max_seq, int) and max_seq > 0 else None
    )
    return {
        "ok": True,
        "identity": _resolve_identity_from_model(model, source),
        "dim": _resolve_dim(model),
        "max_seq_length": _MODEL_MAX_SEQ_LENGTH,
        "has_tokenizer": getattr(model, "tokenizer", None) is not None,
    }


def _op_encode(req: dict[str, Any]) -> dict[str, Any]:
    if _MODEL is None:
        return {"ok": False, "error": "model not loaded"}
    texts = req.get("texts")
    if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
        return {"ok": False, "error": "texts must be a list of strings"}
    if not texts:
        return {"ok": False, "error": "texts is empty"}
    normalize = bool(req.get("normalize", True))
    batch_size = int(req.get("batch_size", 32))
    try:
        import numpy as np  # local import to keep module top-level lean
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"numpy import failed: {exc}"}
    try:
        embeddings = _MODEL.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"encode failed: {exc}"}
    arr = np.ascontiguousarray(embeddings)
    if arr.ndim != 2:
        return {"ok": False, "error": f"expected 2D, got shape {arr.shape}"}
    return {
        "ok": True,
        "embeddings_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }


def _op_tokenize_lengths_file(req: dict[str, Any]) -> dict[str, Any]:
    """File-based truncation accounting.

    Parent writes corpus text to JSONL and receives only small metadata
    over stdout. Full text and full length vectors never traverse the
    stdin/stdout pipe.
    """
    if _MODEL is None:
        return {"ok": False, "error": "model not loaded"}
    input_path = req.get("input_path")
    output_path = req.get("output_path")
    if not isinstance(input_path, str) or not input_path:
        return {"ok": False, "error": "input_path required"}
    if not isinstance(output_path, str) or not output_path:
        return {"ok": False, "error": "output_path required"}
    tokenizer = getattr(_MODEL, "tokenizer", None)
    if tokenizer is None:
        return {"ok": False, "error": "model has no tokenizer"}
    lengths: list[int] = []
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.rstrip("\n")
                if not line:
                    continue
                try:
                    text = json.loads(line)
                except json.JSONDecodeError as exc:
                    return {
                        "ok": False,
                        "error": f"bad JSONL at line {line_no}: {exc}",
                    }
                if not isinstance(text, str):
                    return {
                        "ok": False,
                        "error": f"line {line_no} is not a JSON string",
                    }
                enc = tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    return_attention_mask=False,
                )
                ids = enc.get("input_ids", enc) if hasattr(enc, "get") else enc
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    lengths.append(len(ids[0]))
                else:
                    lengths.append(len(ids))
    except OSError as exc:
        return {"ok": False, "error": f"read input failed: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"tokenize failed: {exc}"}
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"lengths": lengths}, f)
            f.flush()
    except OSError as exc:
        return {"ok": False, "error": f"write output failed: {exc}"}
    return {"ok": True, "output_path": output_path, "n_texts": len(lengths)}


def _op_encode_file(req: dict[str, Any]) -> dict[str, Any]:
    """File-based corpus encoding.

    Parent writes texts to ``input_path`` (one JSON-encoded string per line,
    UTF-8). Worker reads, encodes, writes ``output_path`` as ``.npy``, and
    returns only small JSON metadata. This avoids streaming megabyte-sized
    corpora through the stdin pipe (which has a small fixed kernel buffer
    and would block the parent before the timeout kicks in).
    """
    if _MODEL is None:
        return {"ok": False, "error": "model not loaded"}
    input_path = req.get("input_path")
    output_path = req.get("output_path")
    if not isinstance(input_path, str) or not input_path:
        return {"ok": False, "error": "input_path required"}
    if not isinstance(output_path, str) or not output_path:
        return {"ok": False, "error": "output_path required"}
    normalize = bool(req.get("normalize", True))
    batch_size = int(req.get("batch_size", 32))
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"numpy import failed: {exc}"}
    try:
        texts: list[str] = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.rstrip("\n")
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    return {
                        "ok": False,
                        "error": f"bad JSONL at line {line_no}: {exc}",
                    }
                if not isinstance(value, str):
                    return {
                        "ok": False,
                        "error": f"line {line_no} is not a JSON string",
                    }
                texts.append(value)
    except OSError as exc:
        return {"ok": False, "error": f"read input failed: {exc}"}
    if not texts:
        return {"ok": False, "error": "input file is empty"}
    try:
        embeddings = _MODEL.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"encode failed: {exc}"}
    arr = np.ascontiguousarray(embeddings)
    if arr.ndim != 2:
        return {"ok": False, "error": f"expected 2D, got shape {arr.shape}"}
    if arr.shape[0] != len(texts):
        return {
            "ok": False,
            "error": (
                f"row count mismatch: input had {len(texts)} texts, "
                f"encoder returned {arr.shape[0]} rows"
            ),
        }
    try:
        np.save(output_path, arr, allow_pickle=False)
    except OSError as exc:
        return {"ok": False, "error": f"write output failed: {exc}"}
    return {
        "ok": True,
        "output_path": output_path,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_texts": len(texts),
    }


_OPS = {
    "load": _op_load,
    "encode": _op_encode,
    "encode_file": _op_encode_file,
    "tokenize_lengths_file": _op_tokenize_lengths_file,
}


def main() -> int:  # pragma: no cover - subprocess entry
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "error": f"bad JSON: {exc}"})
            continue
        op = req.get("op")
        if op == "shutdown":
            _emit({"ok": True})
            return 0
        handler = _OPS.get(op)
        if handler is None:
            _emit({"ok": False, "error": f"unknown op: {op!r}"})
            continue
        try:
            _emit(handler(req))
        except Exception as exc:  # noqa: BLE001
            _emit({"ok": False, "error": f"unhandled: {exc}"})
    return 0


if __name__ == "__main__":  # pragma: no cover - subprocess entry
    sys.exit(main())
