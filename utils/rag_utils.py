"""
utils/rag_utils.py
Handles the full RAG pipeline:
  1. Extract text from uploaded PDF
  2. Split text into overlapping chunks
  3. Embed chunks and store in a FAISS index (held in Streamlit session state)
  4. Retrieve the top-k most relevant chunks for a user query
"""

import io
import numpy as np
import faiss
import pypdf

from config.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS
from models.embeddings import embed_texts, embed_query


# ── 1. PDF text extraction ────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Returns
    -------
    str – concatenated text from every page
    """
    try:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)
    except Exception as e:
        raise RuntimeError(f"PDF extraction failed: {e}")


# ── 2. Text chunking ──────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping character-level chunks.

    Parameters
    ----------
    text       : full document text
    chunk_size : max characters per chunk
    overlap    : characters shared between consecutive chunks

    Returns
    -------
    list of chunk strings
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap   # slide forward with overlap

    return chunks


# ── 3. FAISS index builder ────────────────────────────────────────────────────

def build_faiss_index(chunks: list[str]) -> tuple[faiss.IndexFlatL2, list[str]]:
    """
    Embed chunks and build a FAISS flat L2 index.

    Parameters
    ----------
    chunks : list of text chunks

    Returns
    -------
    (faiss_index, chunks) tuple – the index and the original chunk list
    """
    try:
        vectors = embed_texts(chunks)
        matrix = np.array(vectors, dtype="float32")

        dimension = matrix.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(matrix)

        return index, chunks
    except Exception as e:
        raise RuntimeError(f"FAISS index build failed: {e}")


# ── 4. Retrieval ──────────────────────────────────────────────────────────────

def retrieve_relevant_chunks(
    query: str,
    faiss_index: faiss.IndexFlatL2,
    chunks: list[str],
    top_k: int = TOP_K_RESULTS,
) -> str:
    """
    Retrieve the top-k most relevant chunks for the given query.

    Parameters
    ----------
    query       : user's question
    faiss_index : the pre-built FAISS index
    chunks      : original list of text chunks (same order as index)
    top_k       : number of chunks to return

    Returns
    -------
    str – the concatenated relevant chunks, ready to inject into LLM context
    """
    try:
        query_vector = np.array([embed_query(query)], dtype="float32")
        distances, indices = faiss_index.search(query_vector, top_k)

        retrieved = []
        for rank, idx in enumerate(indices[0]):
            if idx < len(chunks):
                retrieved.append(f"[Excerpt {rank + 1}]\n{chunks[idx]}")

        return "\n\n---\n\n".join(retrieved) if retrieved else ""
    except Exception as e:
        raise RuntimeError(f"Retrieval failed: {e}")


# ── 5. Convenience: full pipeline from bytes → index ─────────────────────────

def process_uploaded_pdf(file_bytes: bytes) -> tuple[faiss.IndexFlatL2, list[str], int]:
    """
    End-to-end: bytes → extracted text → chunks → FAISS index.

    Returns
    -------
    (faiss_index, chunks, num_chunks)
    """
    text = extract_text_from_pdf(file_bytes)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No readable text found in the uploaded PDF.")
    index, chunks = build_faiss_index(chunks)
    return index, chunks, len(chunks)
