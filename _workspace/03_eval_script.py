"""Retrieval quality evaluation: TF-IDF vs BM25 vs Semantic vs Hybrid.

Computes Recall@k, MRR, and nDCG@k across five base configurations and runs
an alpha sweep for both hybrid variants. Writes a report (Markdown tables +
raw JSON) alongside this script.

Dependencies:
    - numpy
    - scikit-learn
    - rank_bm25
    - (optional) sentence-transformers + torch: required for semantic and
      hybrid configurations. If the import fails, the script gracefully
      falls back to keyword-only configurations and records that fact in
      the report.

Run from the project root:
    python _workspace/03_eval_script.py

Inputs:
    _workspace/03_eval_dataset.json  — query/relevance judgments

Outputs:
    _workspace/03_eval_results.json  — raw metric dump
    (feeds into _workspace/03_evaluator_report.md, written separately)
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

# Make sure the project root is on sys.path so we can import the searchers.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bm25_search import BM25Searcher  # noqa: E402
from keyword_search import KeywordSearcher  # noqa: E402

# Semantic is optional — loading may require network for model download.
_SEMANTIC_OK = True
_SEMANTIC_ERR: str | None = None
try:
    from hybrid_search import HybridSearcher  # noqa: E402
    from semantic_search import SemanticSearcher  # noqa: E402
except Exception as exc:  # noqa: BLE001
    _SEMANTIC_OK = False
    _SEMANTIC_ERR = f"{type(exc).__name__}: {exc}"


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluator")
log.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# IR metrics (see .claude/skills/retrieval-quality-eval/SKILL.md)
# ---------------------------------------------------------------------------

def recall_at_k(retrieved: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(list(retrieved)[:k])
    return len(top_k & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[int], relevant: set[int], k: int) -> float:
    top_k = list(retrieved)[:k]
    if not top_k:
        return 0.0
    return sum(1 for i in top_k if i in relevant) / len(top_k)


def reciprocal_rank(retrieved: Sequence[int], relevant: set[int]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[int], relevant: set[int], k: int) -> float:
    gains = [1.0 if d in relevant else 0.0 for d in list(retrieved)[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Ranking producers
# ---------------------------------------------------------------------------

def _ranked_indices_from_scores(scores: np.ndarray) -> List[int]:
    return [int(i) for i in np.argsort(-scores)]


def rank_keyword_only(searcher, query: str) -> List[int]:
    """Use a keyword-only searcher (TF-IDF or BM25) directly."""
    scores = searcher.score(query)
    return _ranked_indices_from_scores(scores)


def rank_hybrid(engine: "HybridSearcher", query: str, top_k: int) -> List[int]:
    """Use HybridSearcher.search to produce the ranking."""
    results = engine.search(query, top_k=top_k)
    return [r.index for r in results]


# ---------------------------------------------------------------------------
# Corpus / dataset
# ---------------------------------------------------------------------------

def corpus_fingerprint(docs: Sequence[str]) -> str:
    joined = "\n".join(docs)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load_dataset(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

K_LIST = (1, 3, 5, 10)


def evaluate_ranker(
    rank_fn,
    queries: List[Dict[str, Any]],
    n_docs: int,
) -> Dict[str, float]:
    """Apply rank_fn(query_text) -> list[int] to every query, aggregate metrics."""
    agg = {f"recall@{k}": [] for k in K_LIST}
    agg.update({f"precision@{k}": [] for k in K_LIST})
    agg["mrr"] = []
    agg["ndcg@5"] = []
    agg["ndcg@10"] = []
    for q in queries:
        relevant = set(int(x) for x in q["relevant"])
        try:
            ranking = rank_fn(q["text"])
        except Exception as exc:  # noqa: BLE001
            log.warning("Query %s failed (%s); skipping.", q["id"], exc)
            continue
        for k in K_LIST:
            agg[f"recall@{k}"].append(recall_at_k(ranking, relevant, k))
            agg[f"precision@{k}"].append(precision_at_k(ranking, relevant, k))
        agg["mrr"].append(reciprocal_rank(ranking, relevant))
        agg["ndcg@5"].append(ndcg_at_k(ranking, relevant, 5))
        agg["ndcg@10"].append(ndcg_at_k(ranking, relevant, min(10, n_docs)))
    return {m: float(np.mean(v)) if v else 0.0 for m, v in agg.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    here = Path(__file__).resolve().parent
    dataset_path = here / "03_eval_dataset.json"
    results_path = here / "03_eval_results.json"

    data = load_dataset(dataset_path)
    docs: List[str] = data["documents"]
    queries: List[Dict[str, Any]] = data["queries"]
    fp = corpus_fingerprint(docs)
    data["corpus_fingerprint"] = fp
    with dataset_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    n_docs = len(docs)
    log.info("Loaded %d docs, %d queries, fp=%s", n_docs, len(queries), fp[:16])

    results: Dict[str, Any] = {
        "corpus_fingerprint": fp,
        "n_docs": n_docs,
        "n_queries": len(queries),
        "semantic_available": _SEMANTIC_OK,
        "semantic_error": _SEMANTIC_ERR,
        "query_types": _query_type_breakdown(queries),
        "base_configs": {},
        "alpha_sweep_tfidf": {},
        "alpha_sweep_bm25": {},
    }

    # --- Keyword-only baselines (always run) -------------------------------
    log.info("Fitting TF-IDF (keyword-only) ...")
    tfidf = KeywordSearcher().fit(docs)
    log.info("Fitting BM25 (keyword-only) ...")
    bm25 = BM25Searcher().fit(docs)

    results["base_configs"]["tfidf_only"] = evaluate_ranker(
        lambda q: rank_keyword_only(tfidf, q), queries, n_docs
    )
    results["base_configs"]["bm25_only"] = evaluate_ranker(
        lambda q: rank_keyword_only(bm25, q), queries, n_docs
    )

    if not _SEMANTIC_OK:
        log.warning(
            "semantic-search imports failed (%s); skipping semantic / hybrid "
            "configurations.", _SEMANTIC_ERR,
        )
        _dump(results, results_path)
        return 0

    # --- Build engines that use the shared semantic backend ----------------
    log.info("Building shared SemanticSearcher (may download model the first time) ...")
    try:
        shared_sem = SemanticSearcher()
        shared_sem.fit(docs)
    except Exception as exc:  # noqa: BLE001
        log.error("Semantic backend failed to fit: %s", exc)
        results["semantic_available"] = False
        results["semantic_error"] = f"fit failure: {type(exc).__name__}: {exc}"
        _dump(results, results_path)
        return 0

    def _hybrid(alpha: float, backend: str) -> "HybridSearcher":
        engine = HybridSearcher(alpha=alpha, keyword_backend=backend)
        engine._semantic = shared_sem  # reuse cached embeddings
        # still need the keyword side fit
        engine._documents = list(docs)
        if backend == "tfidf":
            engine._keyword = KeywordSearcher().fit(docs)
        else:
            engine._keyword = BM25Searcher().fit(docs)
        engine._is_fit = True
        # Bypassing fit() means we have to manually mark the semantic side
        # as usable; otherwise search() forces keyword-only fallback.
        engine._semantic_ok = bool(getattr(shared_sem, "is_available", True))
        return engine

    # --- Semantic-only (alpha=0.0, backend choice is irrelevant) -----------
    sem_engine = _hybrid(0.0, "tfidf")
    results["base_configs"]["semantic_only"] = evaluate_ranker(
        lambda q: rank_hybrid(sem_engine, q, top_k=n_docs), queries, n_docs
    )

    # --- Hybrid @ alpha=0.5 for each backend -------------------------------
    hy_tfidf = _hybrid(0.5, "tfidf")
    hy_bm25 = _hybrid(0.5, "bm25")
    results["base_configs"]["hybrid_tfidf_a0.5"] = evaluate_ranker(
        lambda q: rank_hybrid(hy_tfidf, q, top_k=n_docs), queries, n_docs
    )
    results["base_configs"]["hybrid_bm25_a0.5"] = evaluate_ranker(
        lambda q: rank_hybrid(hy_bm25, q, top_k=n_docs), queries, n_docs
    )

    # --- Alpha sweep -------------------------------------------------------
    alphas = [round(x * 0.1, 2) for x in range(0, 11)]
    for a in alphas:
        eng_t = _hybrid(a, "tfidf")
        eng_b = _hybrid(a, "bm25")
        results["alpha_sweep_tfidf"][f"{a:.1f}"] = evaluate_ranker(
            lambda q, e=eng_t: rank_hybrid(e, q, top_k=n_docs), queries, n_docs
        )
        results["alpha_sweep_bm25"][f"{a:.1f}"] = evaluate_ranker(
            lambda q, e=eng_b: rank_hybrid(e, q, top_k=n_docs), queries, n_docs
        )
        log.info("alpha=%.1f done", a)

    _dump(results, results_path)
    return 0


def _query_type_breakdown(queries: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for q in queries:
        t = q.get("type", "unknown")
        counts[t] = counts.get(t, 0) + 1
    return counts


def _dump(results: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info("Wrote results: %s", path)


if __name__ == "__main__":
    raise SystemExit(main())
