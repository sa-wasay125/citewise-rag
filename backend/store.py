"""
store.py
--------
The document library: every indexed document lives in one FAISS index.

  - One exact inner-product index (IndexFlatIP) holds the passages of all
    documents; `chunks[i]` is the metadata of vector row i.
  - Search is scoped per document with a FAISS ID selector, so a question
    can target one document, a chosen subset, or the whole library, and
    every document gets a fair share of results.
  - Removing a document rebuilds the index from the remaining vectors
    (reconstructed from the flat index, so nothing is re-embedded).
  - Documents belong to a workspace. Bundled sample documents live in the
    read-only "samples" workspace and are visible to everyone; uploads are
    visible only to the workspace (browser session) that added them. That
    keeps visitors of a public deployment from seeing each other's files.
  - The library is persisted as library.faiss + library.pkl and guarded by
    a lock, because uploads run in worker threads.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from backend.utils.file_handler import FAISS_INDEX_DIR

SAMPLES_WORKSPACE = "samples"
INDEX_FILE = os.path.join(FAISS_INDEX_DIR, "library.faiss")
STATE_FILE = os.path.join(FAISS_INDEX_DIR, "library.pkl")


class Library:
    """Thread-safe multi-document vector store."""

    def __init__(self, index_file: str = INDEX_FILE, state_file: str = STATE_FILE):
        self._index_file = index_file
        self._state_file = state_file
        self._lock = threading.RLock()
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self.documents: Dict[str, Dict[str, Any]] = {}
        self._rows: Dict[str, np.ndarray] = {}
        self.version = 0  # bumped on every change; keys the answer cache
        self._load()

    # ── persistence ──────────────────────────────
    def _load(self):
        if not (os.path.exists(self._index_file) and os.path.exists(self._state_file)):
            return
        try:
            index = faiss.read_index(self._index_file)
            with open(self._state_file, "rb") as f:
                state = pickle.load(f)
        except Exception as e:  # corrupt or incompatible files: start empty
            print(f"[!] Could not load library, starting empty: {e}")
            return
        self.index, self.chunks, self.documents = index, state["chunks"], state["documents"]
        self._reindex_rows()

    def _save(self):
        os.makedirs(os.path.dirname(self._index_file), exist_ok=True)
        if self.index is None or self.index.ntotal == 0:
            for path in (self._index_file, self._state_file):
                if os.path.exists(path):
                    os.remove(path)
            return
        faiss.write_index(self.index, self._index_file)
        with open(self._state_file, "wb") as f:
            pickle.dump({"chunks": self.chunks, "documents": self.documents}, f)

    def _reindex_rows(self):
        self.version += 1
        rows: Dict[str, List[int]] = {}
        for i, c in enumerate(self.chunks):
            rows.setdefault(c["doc_id"], []).append(i)
        self._rows = {d: np.array(r, dtype="int64") for d, r in rows.items()}

    # ── queries about the library ────────────────
    @property
    def dimension(self) -> Optional[int]:
        return self.index.d if self.index is not None else None

    def list(self, workspace: str) -> List[Dict[str, Any]]:
        """Documents visible to `workspace`: the samples plus its own uploads."""
        with self._lock:
            docs = [d for d in self.documents.values()
                    if d["workspace"] in (workspace, SAMPLES_WORKSPACE)]
        # Own uploads first (newest first), then the samples by name.
        return sorted(docs, key=lambda d: (d["workspace"] == SAMPLES_WORKSPACE,
                                          -d["added_at"] if d["workspace"] != SAMPLES_WORKSPACE else 0,
                                          d["filename"].lower()))

    def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.documents.get(doc_id)

    def find(self, filename: str, workspace: str) -> Optional[Dict[str, Any]]:
        for d in self.documents.values():
            if d["filename"] == filename and d["workspace"] == workspace:
                return d
        return None

    def count(self, workspace: str) -> int:
        return sum(1 for d in self.documents.values() if d["workspace"] == workspace)

    # ── mutations ────────────────────────────────
    def add(self, filename: str, workspace: str, embeddings: np.ndarray,
            chunk_meta: List[Dict[str, Any]], pages: int) -> Dict[str, Any]:
        """Add a document (replacing one with the same name in the same workspace)."""
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        with self._lock:
            if self.index is not None and self.index.d != embeddings.shape[1]:
                # Built with another embedding model: vectors are incomparable.
                print("[!] Embedding dimension changed, clearing the library")
                self.index, self.chunks, self.documents = None, [], {}

            existing = self.find(filename, workspace)
            if existing:
                self._remove_locked(existing["id"])

            doc = {
                "id": uuid.uuid4().hex[:10],
                "filename": filename,
                "workspace": workspace,
                "pages": pages,
                "chunks": len(chunk_meta),
                "added_at": time.time(),
                "sample": workspace == SAMPLES_WORKSPACE,
            }
            if self.index is None:
                self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
            self.chunks.extend({**c, "doc_id": doc["id"]} for c in chunk_meta)
            self.documents[doc["id"]] = doc
            self._reindex_rows()
            self._save()
            return doc

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.documents:
                return False
            self._remove_locked(doc_id)
            self._save()
            return True

    def _remove_locked(self, doc_id: str):
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        if keep:
            vectors = self.index.reconstruct_n(0, self.index.ntotal)[keep]
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(np.ascontiguousarray(vectors))
            self.index = index
        else:
            self.index = None
        self.chunks = [self.chunks[i] for i in keep]
        self.documents.pop(doc_id, None)
        self._reindex_rows()

    # ── search ───────────────────────────────────
    def search(self, query_vector: np.ndarray, doc_ids: List[str], top_k: int) -> List[Dict[str, Any]]:
        """
        Top `top_k` passages *per document* in `doc_ids`, best first.

        Each hit is a copy of the chunk metadata plus "score" (cosine
        similarity) and "row" (its position in the index, a stable key until
        the library next changes).
        """
        q = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        with self._lock:
            if self.index is None:
                return []
            if q.shape[1] != self.index.d:
                raise RuntimeError(
                    f"The library was built with a different embedding model "
                    f"({self.index.d}-dim, current model is {q.shape[1]}-dim). "
                    f"Please upload your documents again."
                )
            faiss.normalize_L2(q)
            hits = []
            for doc_id in doc_ids:
                rows = self._rows.get(doc_id)
                if rows is None:
                    continue
                params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows))
                scores, idx = self.index.search(q, min(top_k, len(rows)), params=params)
                for score, row in zip(scores[0], idx[0]):
                    if row == -1:
                        continue
                    hits.append({**self.chunks[row], "score": float(score), "row": int(row)})
        return sorted(hits, key=lambda h: h["score"], reverse=True)


_library: Optional[Library] = None
_library_lock = threading.Lock()


def get_library() -> Library:
    """The process-wide library, loaded from disk on first use."""
    global _library
    with _library_lock:
        if _library is None:
            _library = Library()
        return _library
