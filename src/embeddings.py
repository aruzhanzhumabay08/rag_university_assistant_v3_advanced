from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_vector_size() -> int:
    dim = get_model().get_sentence_embedding_dimension()
    if dim is None:
        raise RuntimeError(f"Could not determine embedding dimension for {EMBEDDING_MODEL}")
    return int(dim)


def embed_text(text: str) -> list[float]:
    return get_model().encode(text, normalize_embeddings=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
