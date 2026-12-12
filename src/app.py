import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.rag_pipeline import answer_question
from src.vector_database import get_collection_stats
from src.config import (
    TOP_K,
    SCORE_THRESHOLD,
    EMBEDDING_MODEL,
    LLM_PROVIDER,
    RAG_MODE,
    RERANKER_MODEL,
    RERANK_SCORE_THRESHOLD,
)

st.set_page_config(page_title="University RAG Assistant (Advanced)", page_icon="🎓", layout="wide")

st.title("🎓 University Knowledge Base RAG Assistant")
st.caption(
    "Advanced RAG (Context-Enriched Chunking + Hybrid Dense/BM25 RRF + Cross-Encoder Re-ranking) "
    "over university academic policies, courses, exams, scholarships, dormitories, and campus services."
)

MODE_LABELS = {
    "hybrid_rerank": "Advanced: Hybrid (Dense + BM25 RRF) + Cross-Encoder Re-rank",
    "enriched_chunking": "Iteration 1: Enriched Chunking + Query Normalization",
    "baseline": "Baseline (v3): Dense Vector Search Only",
}
MODE_KEYS = list(MODE_LABELS.keys())
default_idx = MODE_KEYS.index(RAG_MODE) if RAG_MODE in MODE_KEYS else 0

with st.sidebar:
    st.header("System Status")
    try:
        stats = get_collection_stats()
        if stats["exists"]:
            st.success(f"Qdrant Connected · {stats['points_count']} chunks indexed")
        else:
            st.warning("Qdrant connected, but collection is empty. Run ingestion script.")
        categories = ["All"] + stats["categories"]
    except Exception as exc:
        st.error(f"Qdrant Offline: {exc}")
        categories = ["All"]

    st.divider()
    st.header("Retrieval Settings")
    selected_mode = st.selectbox(
        "RAG Mode",
        options=MODE_KEYS,
        index=default_idx,
        format_func=lambda k: MODE_LABELS[k],
    )
    selected_category = st.selectbox("Filter by Category", options=categories, index=0)
    top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=TOP_K)

    if selected_mode == "hybrid_rerank":
        rerank_threshold = st.slider(
            "Min Cross-Encoder Score (OOD Filter)",
            min_value=-6.0,
            max_value=4.0,
            value=RERANK_SCORE_THRESHOLD,
            step=0.5,
        )
        score_threshold = SCORE_THRESHOLD
    else:
        score_threshold = st.slider(
            "Min Cosine Similarity Score",
            min_value=0.0,
            max_value=0.9,
            value=SCORE_THRESHOLD,
            step=0.05,
        )
        rerank_threshold = RERANK_SCORE_THRESHOLD

    st.caption(
        f"Provider: `{LLM_PROVIDER}`\n\n"
        f"Embeddings: `{EMBEDDING_MODEL}`\n\n"
        f"Re-ranker: `{RERANKER_MODEL}`"
    )

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


def _render_sources(sources: list[dict], meta: dict | None = None):
    if meta:
        st.caption(
            f"Mode: `{meta.get('rag_mode', 'N/A')}` · "
            f"Retrieval latency: `{meta.get('retrieval_ms', 0)} ms`"
        )
    if sources:
        with st.expander(f"View {len(sources)} Retrieved Sources"):
            for i, src in enumerate(sources, start=1):
                score_parts = []
                if "rerank_score" in src:
                    score_parts.append(f"rerank: `{src['rerank_score']:.3f}`")
                if "rrf_score" in src:
                    score_parts.append(f"rrf: `{src['rrf_score']:.4f}`")
                if "dense_score" in src:
                    score_parts.append(f"dense: `{src['dense_score']:.3f}`")
                if "bm25_score" in src:
                    score_parts.append(f"bm25: `{src['bm25_score']:.2f}`")
                if not score_parts:
                    score_parts.append(f"score: `{src.get('score', 0):.3f}`")

                st.markdown(
                    f"**{i}. {src.get('title', 'Document')}** — *{src.get('section', 'N/A')}* "
                    f"({' · '.join(score_parts)})"
                )
                st.caption(
                    f"ID: `{src.get('document_id', 'N/A')}` | "
                    f"File: `{src.get('source', 'unknown')}` | "
                    f"Category: `{src.get('category', 'General')}`"
                )
                st.write(src.get("text", ""))
                st.divider()


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg.get("sources", []), msg.get("meta"))

if prompt := st.chat_input("e.g., What are the prerequisites for OPT-201?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents and generating answer..."):
            try:
                result = answer_question(
                    question=prompt.strip(),
                    top_k=top_k,
                    category=selected_category,
                    score_threshold=score_threshold,
                    rag_mode=selected_mode,
                    rerank_threshold=rerank_threshold,
                )
                st.markdown(result["answer"])
                meta = {
                    "rag_mode": result.get("rag_mode"),
                    "retrieval_ms": result.get("retrieval_ms"),
                }
                _render_sources(result["sources"], meta)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "meta": meta,
                    }
                )
            except Exception as exc:
                st.error(f"Error: {exc}")
                st.info(
                    "Verify that Qdrant is running (`docker compose up -d`), "
                    "documents are ingested (`python -m scripts.ingest_documents --reset`), "
                    "and `.env` is configured."
                )
