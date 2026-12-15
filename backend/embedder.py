"""
embedder.py
-----------
Embedding stage of the RAG pipeline.

  - Embeds text locally with a sentence-transformers model
    (default BAAI/bge-base-en-v1.5: 768-dim, no API key, ~440 MB download
    on first run, offline after). BGE models expect an instruction prefix
    on queries (not on passages); that is applied automatically.
  - Vectors are L2-normalised, so inner product equals cosine similarity.
  - index_document() runs the whole ingestion path for one PDF:
    extract -> chunk -> embed -> add to the document library.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.utils.file_handler import EMBEDDING_MODEL

# Loaded once at import; shared by indexing and query-time search.
_model = SentenceTransformer(EMBEDDING_MODEL)

# BGE retrieval models are trained with this instruction on the query side.
QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
    if "bge" in EMBEDDING_MODEL.lower() else ""
)


def embed_query(text: str) -> np.ndarray:
    """Embed a search query into a unit-length float32 vector."""
    return _model.encode(QUERY_PREFIX + text, normalize_embeddings=True).astype(np.float32)


def embed_chunks(chunks: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Embed every chunk (in batches) and collect its metadata.

    Returns (embeddings, metadata) where row i of the float32 embeddings
    array corresponds to metadata[i].
    """
    if not chunks:
        raise ValueError("No chunks to embed. Check the document text.")

    print(f"[OK] Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = _model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    ).astype(np.float32)

    metadata = [
        {
            "text": c["text"],
            "source": c["source"],
            "page_number": c["page_number"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]
    return embeddings, metadata


def index_document(chunks: List[Dict[str, Any]], filename: str, workspace: str) -> Dict[str, Any]:
    """Embed a processed PDF's chunks and add it to the library. Returns the document record."""
    from backend.store import get_library

    embeddings, metadata = embed_chunks(chunks)
    pages = max(c["page_number"] for c in chunks)
    doc = get_library().add(filename, workspace, embeddings, metadata, pages)
    print(f"[OK] Indexed '{filename}' ({len(chunks)} passages) into workspace '{workspace}'")
    return doc
