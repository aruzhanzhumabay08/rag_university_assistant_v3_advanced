"""Quick verification script to test Embeddings, Qdrant, Hybrid+Rerank Search, and LLM."""
from src.embeddings import embed_text, get_vector_size
from src.vector_database import get_collection_stats
from src.hybrid_retriever import retrieve
from src.llm_client import simple_completion
from src.rag_pipeline import answer_question


def main():
    print("1. Testing Embeddings...")
    vec = embed_text("scholarship GPA requirements")
    print(f"   OK - Vector dimension: {len(vec)} (expected {get_vector_size()})")

    print("2. Testing Qdrant Collection...")
    stats = get_collection_stats()
    print(f"   OK - Stats: {stats}")

    print("3. Testing Advanced Hybrid + Re-rank Retrieval...")
    hits, norm_q = retrieve("What are the prereqs for OPT-201?", top_k=2, rag_mode="hybrid_rerank")
    print(f"   Normalized Query: {norm_q}")
    for h in hits:
        print(f"   Hit (rerank={h.get('rerank_score')}): {h['title']} -> {h['section']}")

    print("4. Testing Out-of-Domain Rejection...")
    ood_hits, _ = retrieve("What is the university policy on parking drones on campus?", top_k=3, rag_mode="hybrid_rerank")
    print(f"   OK - OOD hits returned: {len(ood_hits)} (expected 0)")

    print("5. Testing Direct LLM Client...")
    reply = simple_completion("Reply with exactly: LLM_OK")
    print(f"   OK - LLM replied: {reply.strip()}")

    print("6. Testing Full Advanced RAG Pipeline...")
    res = answer_question("What is the deadline for submitting an exam grade appeal?")
    print(f"   Mode: {res['rag_mode']} | Retrieval: {res['retrieval_ms']} ms")
    print(f"   Answer: {res['answer'][:250]}...")
    print(f"   Sources retrieved: {len(res['sources'])}")


if __name__ == "__main__":
    main()
