import time
from src.hybrid_retriever import retrieve
from src.llm_client import generate_answer
from src.config import TOP_K, SCORE_THRESHOLD, RAG_MODE, RERANK_SCORE_THRESHOLD


def answer_question(
    question: str,
    top_k: int = TOP_K,
    category: str | None = None,
    score_threshold: float = SCORE_THRESHOLD,
    rag_mode: str = RAG_MODE,
    rerank_threshold: float = RERANK_SCORE_THRESHOLD,
) -> dict:
    t0 = time.perf_counter()
    retrieved, normalized_query = retrieve(
        query=question,
        top_k=top_k,
        category=category,
        score_threshold=score_threshold,
        rag_mode=rag_mode,
        rerank_threshold=rerank_threshold,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    if not retrieved:
        return {
            "answer": (
                "The university knowledge base documents do not cover this topic. "
                "Please contact the relevant university office or try rephrasing your question."
            ),
            "sources": [],
            "rag_mode": rag_mode,
            "normalized_query": normalized_query,
            "retrieval_ms": round(retrieval_ms, 1),
        }

    context = "\n\n---\n\n".join(
        f"Document: {item.get('title', 'Unknown')} "
        f"| ID: {item.get('document_id', 'N/A')} "
        f"| Section: {item.get('section', 'N/A')} "
        f"| Source: {item.get('source', 'unknown')}\n{item.get('text', '')}"
        for item in retrieved
    )
    answer = generate_answer(question, context)
    return {
        "answer": answer,
        "sources": retrieved,
        "rag_mode": rag_mode,
        "normalized_query": normalized_query,
        "retrieval_ms": round(retrieval_ms, 1),
    }
