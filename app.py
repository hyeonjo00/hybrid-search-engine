"""Streamlit demo for the hybrid search engine."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import altair as alt
from hybrid_search import HybridSearcher

st.set_page_config(
    page_title="Hybrid Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── font & base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── hero header ── */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem 2rem;
    margin-bottom: 1.5rem;
    color: white;
}
.hero h1 { font-size: 2.2rem; font-weight: 700; margin: 0 0 .3rem 0; letter-spacing: -0.5px; }
.hero p  { color: #94a3b8; font-size: .95rem; margin: 0; }

/* ── result cards ── */
.result-card {
    background: #ffffff08;
    border: 1px solid #ffffff14;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: .75rem;
    transition: border-color .2s;
}
.result-card:hover { border-color: #6366f1; }

.rank-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    font-weight: 700;
    font-size: .8rem;
    border-radius: 999px;
    padding: .15rem .6rem;
    margin-right: .5rem;
}
.doc-text { font-size: 1.05rem; font-weight: 500; line-height: 1.5; }

/* ── score pill ── */
.score-pill {
    display: inline-block;
    border-radius: 8px;
    padding: .25rem .65rem;
    font-size: .78rem;
    font-weight: 600;
    margin-right: .4rem;
}
.pill-final    { background: #6366f122; color: #818cf8; border: 1px solid #6366f144; }
.pill-keyword  { background: #f59e0b22; color: #fbbf24; border: 1px solid #f59e0b44; }
.pill-semantic { background: #10b98122; color: #34d399; border: 1px solid #10b98144; }

/* ── stat cards ── */
.stat-grid { display: flex; gap: .75rem; margin-bottom: 1.2rem; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 120px;
    background: #ffffff08;
    border: 1px solid #ffffff14;
    border-radius: 12px;
    padding: .9rem 1rem;
    text-align: center;
}
.stat-val  { font-size: 1.6rem; font-weight: 700; line-height: 1; }
.stat-lbl  { font-size: .75rem; color: #94a3b8; margin-top: .25rem; }

/* ── badge ── */
.badge-hybrid   { color: #34d399; font-size:.8rem; }
.badge-fallback { color: #fbbf24; font-size:.8rem; }

/* ── progress bar wrapper ── */
.bar-bg { background: #ffffff12; border-radius: 999px; height: 6px; margin-top: .35rem; }
.bar-fill { border-radius: 999px; height: 6px; }

/* ── query tag ── */
.query-tag {
    display: inline-block;
    background: #6366f122;
    border: 1px solid #6366f155;
    color: #a5b4fc;
    border-radius: 8px;
    padding: .2rem .8rem;
    font-size: .85rem;
    font-style: italic;
    margin-bottom: 1rem;
}

/* ── section label ── */
.section-label {
    font-size: .7rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: .08em;
    color: #64748b; margin-bottom: .5rem;
}

/* ── sidebar tweaks ── */
section[data-testid="stSidebar"] { background: #0f172a; }
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔍 Hybrid Search Engine</h1>
  <p>TF-IDF &nbsp;·&nbsp; BM25 &nbsp;·&nbsp; Sentence-Transformers (all-MiniLM-L6-v2) &nbsp;·&nbsp; Weighted Score &amp; RRF Fusion</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
DEFAULT_CORPUS = [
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

with st.sidebar:
    st.markdown("### ⚙️ Engine Settings")

    alpha = st.slider(
        "Alpha",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="0 = pure semantic · 1 = pure keyword",
    )

    kw_pct  = int(alpha * 100)
    sem_pct = 100 - kw_pct
    st.markdown(f"""
    <div style="display:flex;gap:.5rem;margin-top:-.4rem;margin-bottom:.8rem">
      <span class="score-pill pill-keyword">Keyword {kw_pct}%</span>
      <span class="score-pill pill-semantic">Semantic {sem_pct}%</span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    keyword_backend = col1.radio("Keyword", ["tfidf", "bm25"])
    fusion_method   = col2.radio("Fusion",  ["weighted_score", "rrf"])

    top_k = st.slider("Top-K results", min_value=1, max_value=10, value=3)

    st.markdown("---")
    st.markdown("### 📄 Corpus")
    corpus_text = st.text_area(
        "One document per line",
        value="\n".join(DEFAULT_CORPUS),
        height=280,
        label_visibility="collapsed",
    )

# ── Build engine ──────────────────────────────────────────────────────────────
documents = [d.strip() for d in corpus_text.splitlines() if d.strip()]

@st.cache_resource(show_spinner="⏳ Loading model…")
def _build_engine(
    docs: tuple[str, ...],
    backend: str,
    fusion: str,
    a: float,
) -> HybridSearcher:
    return HybridSearcher(alpha=a, keyword_backend=backend, fusion_method=fusion).fit(list(docs))

try:
    engine = _build_engine(tuple(documents), keyword_backend, fusion_method, alpha)
except Exception as e:
    st.error(f"Engine build failed: {e}")
    st.stop()

# ── Search bar ────────────────────────────────────────────────────────────────
query = st.text_input(
    "query",
    placeholder="🔎  What are you looking for?",
    label_visibility="collapsed",
)

if not query:
    st.markdown("""
    <div style="text-align:center;padding:3rem 0;color:#475569;">
      <div style="font-size:3rem">🔎</div>
      <div style="font-size:1.1rem;margin-top:.5rem">Enter a query above to start searching</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Run search ────────────────────────────────────────────────────────────────
try:
    results = engine.search(query, top_k=top_k)
except Exception as e:
    st.error(f"Search failed: {e}")
    st.stop()

# ── Summary stats ─────────────────────────────────────────────────────────────
status = results[0].backend_status if results else "unknown"
badge_html = (
    '<span class="badge-hybrid">● hybrid</span>'
    if status == "hybrid" else
    '<span class="badge-fallback">● keyword-only</span>'
)

st.markdown(f'<div class="query-tag">"{query}"</div> &nbsp; {badge_html}', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Results", len(results))
c2.metric("Top Score",    f"{results[0].score:.4f}"          if results else "—")
c3.metric("Keyword",      f"{results[0].keyword_score:.3f}"  if results else "—")
c4.metric("Semantic",     f"{results[0].semantic_score:.3f}" if results else "—")

st.markdown("---")

# ── Two-column layout ─────────────────────────────────────────────────────────
left, right = st.columns([3, 2], gap="large")

# ── Left: Result cards ────────────────────────────────────────────────────────
with left:
    st.markdown('<div class="section-label">Search Results</div>', unsafe_allow_html=True)

    for rank, r in enumerate(results, start=1):
        kw_bar  = int(r.keyword_score  * 100)
        sem_bar = int(r.semantic_score * 100)
        final_bar = int(r.score * 100)

        st.markdown(f"""
        <div class="result-card">
          <div style="margin-bottom:.55rem">
            <span class="rank-badge">#{rank}</span>
            <span class="doc-text">{r.document}</span>
          </div>
          <div>
            <span class="score-pill pill-final">Score {r.score:.4f}</span>
            <span class="score-pill pill-keyword">KW {r.keyword_score:.3f}</span>
            <span class="score-pill pill-semantic">SEM {r.semantic_score:.3f}</span>
          </div>
          <div style="margin-top:.6rem">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem">
              <span style="font-size:.7rem;color:#64748b;width:60px">Final</span>
              <div class="bar-bg" style="flex:1">
                <div class="bar-fill" style="width:{final_bar}%;background:linear-gradient(90deg,#6366f1,#8b5cf6)"></div>
              </div>
              <span style="font-size:.7rem;color:#94a3b8;width:32px;text-align:right">{r.score:.2f}</span>
            </div>
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem">
              <span style="font-size:.7rem;color:#64748b;width:60px">Keyword</span>
              <div class="bar-bg" style="flex:1">
                <div class="bar-fill" style="width:{kw_bar}%;background:linear-gradient(90deg,#f59e0b,#fbbf24)"></div>
              </div>
              <span style="font-size:.7rem;color:#94a3b8;width:32px;text-align:right">{r.keyword_score:.2f}</span>
            </div>
            <div style="display:flex;align-items:center;gap:.5rem">
              <span style="font-size:.7rem;color:#64748b;width:60px">Semantic</span>
              <div class="bar-bg" style="flex:1">
                <div class="bar-fill" style="width:{sem_bar}%;background:linear-gradient(90deg,#10b981,#34d399)"></div>
              </div>
              <span style="font-size:.7rem;color:#94a3b8;width:32px;text-align:right">{r.semantic_score:.2f}</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ── Right: Chart ──────────────────────────────────────────────────────────────
with right:
    st.markdown('<div class="section-label">Score Breakdown</div>', unsafe_allow_html=True)

    chart_data = pd.DataFrame([
        {"rank": f"#{i+1}", "type": "Keyword",  "score": r.keyword_score}
        for i, r in enumerate(results)
    ] + [
        {"rank": f"#{i+1}", "type": "Semantic", "score": r.semantic_score}
        for i, r in enumerate(results)
    ])

    bar_chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("rank:N", title="Rank", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "type:N",
                scale=alt.Scale(
                    domain=["Keyword", "Semantic"],
                    range=["#f59e0b", "#10b981"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            xOffset="type:N",
            tooltip=["rank", "type", alt.Tooltip("score:Q", format=".4f")],
        )
        .properties(height=240)
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False, labelColor="#94a3b8", titleColor="#64748b")
        .configure_legend(labelColor="#94a3b8")
    )
    st.altair_chart(bar_chart, use_container_width=True)

    # ── Final score table ──────────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1rem">All Scores</div>', unsafe_allow_html=True)
    df = pd.DataFrame([
        {
            "Rank": f"#{i+1}",
            "Final": round(r.score, 4),
            "Keyword": round(r.keyword_score, 4),
            "Semantic": round(r.semantic_score, 4),
        }
        for i, r in enumerate(results)
    ])
    st.dataframe(df, hide_index=True, use_container_width=True)
