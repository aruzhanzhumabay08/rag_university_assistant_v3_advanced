"""Hybrid Retrieval (Dense Qdrant + Sparse BM25 via RRF) + Cross-Encoder Re-ranking."""
import re
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient

from src.config import (
    COLLECTION,
    RAG_MODE,
    RERANK_CANDIDATES,
    RERANK_SCORE_THRESHOLD,
    RRF_K,
    SCORE_THRESHOLD,
    TOP_K,
)
from src.query_processor import normalize_query
from src.reranker import rerank
from src.vector_database import fetch_all_chunks, search as dense_search


def _tokenize(text: str) -> list[str]:
    """Tokenizer that preserves hyphenated course/policy IDs (e.g., OPT-201, REG-EXAM-2026-02)."""
    lowered = text.lower()
    # Keep alphanumeric tokens plus hyphenated codes and email-like strings
    tokens = re.findall(r"[a-z0-9]+(?:[-_.@][a-z0-9]+)*", lowered)
    # Also add split sub-tokens for hyphenated IDs so partial matches still work
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok:
            expanded.extend(part for part in tok.split("-") if part)
    return expanded


def _chunk_key(item: dict) -> str:
    return f"{item.get('source', '')}::{item.get('chunk_index', '')}::{item.get('section', '')}"


def bm25_search(
    query: str,
    chunks: list[dict],
    limit: int = 10,
) -> list[dict]:
    if not chunks:
        return []
    corpus_tokens = [
        _tokenize(c.get("embedding_text") or c.get("text", "")) for c in chunks
    ]
    bm25 = BM25Okapi(corpus_tokens)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)
    scored = []
    for chunk, score in zip(chunks, scores):
        if score > 0:
            item = dict(chunk)
            item["bm25_score"] = round(float(score), 4)
            scored.append(item)

    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:limit]


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    rrf_k: int = RRF_K,
    limit: int = RERANK_CANDIDATES,
) -> list[dict]:
    """Fuse dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, dict] = {}
    rrf_scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = _chunk_key(item)
        if key not in fused:
            fused[key] = dict(item)
        else:
            fused[key]["dense_score"] = item.get("dense_score", item.get("score"))
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    for rank, item in enumerate(sparse_results, start=1):
        key = _chunk_key(item)
        if key not in fused:
            fused[key] = dict(item)
        else:
            fused[key]["bm25_score"] = item.get("bm25_score")
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ranked = []
    for key, score in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = fused[key]
        entry["rrf_score"] = round(score, 6)
        entry["score"] = round(score, 6)
        ranked.append(entry)

    return ranked[:limit]


def retrieve(
    query: str,
    top_k: int = TOP_K,
    category: str | None = None,
    score_threshold: float = SCORE_THRESHOLD,
    rag_mode: str = RAG_MODE,
    rerank_threshold: float = RERANK_SCORE_THRESHOLD,
    candidate_k: int = RERANK_CANDIDATES,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
    preloaded_chunks: list[dict] | None = None,
) -> tuple[list[dict], str]:
    """Unified retrieval entry point supporting all 3 experimental modes.

    Returns:
        (retrieved_chunks, normalized_query_used)
    """
    mode = (rag_mode or RAG_MODE).strip().lower()

    if mode == "baseline":
        results = dense_search(
            query=query,
            limit=top_k,
            category=category,
            score_threshold=score_threshold,
            client=client,
            collection_name=collection_name,
        )
        return results, query

    normalized = normalize_query(query)

    if mode == "enriched_chunking":
        results = dense_search(
            query=normalized,
            limit=top_k,
            category=category,
            score_threshold=score_threshold,
            client=client,
            collection_name=collection_name,
        )
        return results, normalized

    # Default / Iteration 2: hybrid_rerank
    # Fetch broader candidate pool from both Dense and BM25 (no strict dense cutoff yet;
    # Cross-Encoder handles precision filtering & OOD rejection).
    pool_size = max(candidate_k, top_k * 3)
    dense_hits = dense_search(
        query=normalized,
        limit=pool_size,
        category=category,
        score_threshold=None,
        client=client,
        collection_name=collection_name,
    )

    chunks_for_bm25 = (
        preloaded_chunks
        if preloaded_chunks is not None
        else fetch_all_chunks(
            category=category, client=client, collection_name=collection_name
        )
    )
    sparse_hits = bm25_search(query=normalized, chunks=chunks_for_bm25, limit=pool_size)

    fused_candidates = reciprocal_rank_fusion(
        dense_results=dense_hits,
        sparse_results=sparse_hits,
        rrf_k=RRF_K,
        limit=pool_size,
    )

    # Re-rank using original user query + normalized context via Cross-Encoder
    reranked = rerank(
        query=normalized,
        candidates=fused_candidates,
        top_k=top_k,
        score_threshold=rerank_threshold,
    )
    return reranked, normalized
