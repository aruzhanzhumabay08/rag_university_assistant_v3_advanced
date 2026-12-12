"""Cross-Encoder re-ranking module for precision retrieval and OOD rejection."""
from sentence_transformers import CrossEncoder
from src.config import RERANKER_MODEL, RERANK_SCORE_THRESHOLD

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 3,
    score_threshold: float | None = RERANK_SCORE_THRESHOLD,
) -> list[dict]:
    """Score (query, candidate) pairs jointly with a Cross-Encoder and filter low-relevance hits."""
    if not candidates:
        return []

    model = get_reranker()
    pairs = [
        (query, item.get("embedding_text") or item.get("text", ""))
        for item in candidates
    ]
    scores = model.predict(pairs)

    reranked: list[dict] = []
    for item, raw_score in zip(candidates, scores):
        score_val = float(raw_score)
        if score_threshold is not None and score_val < score_threshold:
            continue
        enriched_item = dict(item)
        enriched_item["rerank_score"] = round(score_val, 4)
        enriched_item["score"] = round(score_val, 4)
        reranked.append(enriched_item)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]
