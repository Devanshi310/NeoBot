"""
models/embeddings.py
Loads a local sentence-transformer model and exposes an embed() function.
No external API key required – the model is downloaded once and cached.
"""

from sentence_transformers import SentenceTransformer
from config.config import EMBEDDING_MODEL

# Module-level singleton so the model is loaded only once per session
_model: SentenceTransformer | None = None


def _load_model() -> SentenceTransformer:
    """Lazy-load the embedding model (downloaded on first use)."""
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model '{EMBEDDING_MODEL}': {e}")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of text strings.

    Parameters
    ----------
    texts : list of strings to embed

    Returns
    -------
    list of float vectors (one per input string)
    """
    if not texts:
        return []
    try:
        model = _load_model()
        vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return vectors.tolist()
    except Exception as e:
        raise RuntimeError(f"Embedding error: {e}")


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string.

    Parameters
    ----------
    query : the user's search query

    Returns
    -------
    float vector
    """
    results = embed_texts([query])
    return results[0] if results else []
