from uuid import uuid5, NAMESPACE_URL
from qdrant_client import QdrantClient, models
from src.config import QDRANT_URL, COLLECTION, SCORE_THRESHOLD
from src.embeddings import embed_texts, embed_text, get_vector_size


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def ensure_collection(
    recreate: bool = False,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
) -> QdrantClient:
    db = client or get_client()
    vector_size = get_vector_size()
    exists = db.collection_exists(collection_name)

    if recreate and exists:
        db.delete_collection(collection_name)
        exists = False

    if not exists:
        db.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    return db


def upsert_documents(
    documents: list[dict],
    recreate: bool = False,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
    verbose: bool = True,
) -> int:
    if not documents:
        if verbose:
            print("No supported documents found.")
        return 0

    db = ensure_collection(
        recreate=recreate, client=client, collection_name=collection_name
    )
    texts_to_embed = [d.get("embedding_text") or d["text"] for d in documents]
    vectors = embed_texts(texts_to_embed)

    points = []
    for vector, document in zip(vectors, documents):
        point_key = f"{document['source']}::{document['chunk_index']}"
        point_id = str(uuid5(NAMESPACE_URL, point_key))
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=document,
            )
        )

    db.upsert(collection_name=collection_name, points=points)
    if verbose:
        print(f"Uploaded {len(points)} chunks to collection '{collection_name}'.")
    return len(points)


def get_collection_stats(
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
) -> dict:
    db = client or get_client()
    if not db.collection_exists(collection_name):
        return {"exists": False, "points_count": 0, "categories": []}
    info = db.get_collection(collection_name)
    points_count = info.points_count or 0
    categories = set()
    if points_count > 0:
        records, _ = db.scroll(
            collection_name=collection_name,
            limit=500,
            with_payload=["category"],
            with_vectors=False,
        )
        for rec in records:
            cat = (rec.payload or {}).get("category")
            if cat:
                categories.add(cat)
    return {
        "exists": True,
        "points_count": points_count,
        "categories": sorted(categories),
    }


def fetch_all_chunks(
    category: str | None = None,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
) -> list[dict]:
    """Fetch all indexed chunk payloads (optionally filtered by category) for BM25 indexing."""
    db = client or get_client()
    if not db.collection_exists(collection_name):
        return []

    query_filter = None
    if category and category != "All":
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            ]
        )

    chunks: list[dict] = []
    offset = None
    while True:
        records, offset = db.scroll(
            collection_name=collection_name,
            scroll_filter=query_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            if rec.payload:
                chunks.append(dict(rec.payload))
        if offset is None:
            break
    return chunks


def search(
    query: str,
    limit: int = 5,
    category: str | None = None,
    score_threshold: float | None = SCORE_THRESHOLD,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION,
) -> list[dict]:
    db = client or get_client()
    query_vector = embed_text(query)

    query_filter = None
    if category and category != "All":
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            ]
        )

    result = db.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return [
        {
            **(point.payload or {}),
            "score": round(float(point.score), 4),
            "dense_score": round(float(point.score), 4),
        }
        for point in result.points
    ]
