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

import hashlib
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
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


# ──────────────────────────────────────────────
# PRECOMPUTED SAMPLE EMBEDDINGS
# ──────────────────────────────────────────────
# Free hosting restarts the app often (every deploy, after sleeping) and
# loses the index each time. Re-embedding the samples on a shared CPU takes
# tens of seconds, so their embeddings ship with the repo instead. Each cache
# file is keyed by the PDF's bytes, the embedding model and the chunking
# settings; if any of them changes, the cache is ignored and rebuilt.

def _sample_cache_key(pdf_path: Path) -> str:
    from backend.utils.file_handler import CHUNK_SIZE, CHUNK_OVERLAP

    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    return f"{digest}|{EMBEDDING_MODEL}|{CHUNK_SIZE}|{CHUNK_OVERLAP}"


def index_sample(pdf_path: Path, workspace: str, cache_dir: Path) -> Dict[str, Any]:
    """Index a bundled sample PDF, using its precomputed embeddings when valid."""
    from backend.rag_pipeline import process_pdf
    from backend.store import get_library

    cache_file = cache_dir / f"{pdf_path.stem}.npz"
    key = _sample_cache_key(pdf_path)

    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                if str(data["key"]) == key:
                    metadata = json.loads(str(data["metadata"]))
                    embeddings = data["embeddings"].astype(np.float32)
                    pages = max(m["page_number"] for m in metadata)
                    doc = get_library().add(pdf_path.name, workspace, embeddings, metadata, pages)
                    print(f"[OK] Loaded '{pdf_path.name}' from precomputed embeddings")
                    return doc
        except Exception as e:  # corrupt or old-format cache: rebuild it
            print(f"[!] Ignoring sample cache {cache_file.name}: {e}")

    chunks = process_pdf(str(pdf_path))
    embeddings, metadata = embed_chunks(chunks)
    pages = max(c["page_number"] for c in chunks)
    doc = get_library().add(pdf_path.name, workspace, embeddings, metadata, pages)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, key=np.array(key), embeddings=embeddings,
                            metadata=np.array(json.dumps(metadata)))
    except OSError:
        pass  # read-only deployment: the cache is an optimisation only
    print(f"[OK] Indexed '{pdf_path.name}' ({len(chunks)} passages) into workspace '{workspace}'")
    return doc
