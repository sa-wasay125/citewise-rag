"""
main.py
-------
Citewise FastAPI backend.

Endpoints:
  GET    /health                 Health check, settings, library size
  GET    /documents              Documents visible to this workspace
  POST   /documents              Upload a PDF and add it to the library
  DELETE /documents/{id}         Remove one of your documents
  POST   /query                  Ask across all or some documents
  POST   /upload                 Alias of POST /documents (v1 clients)

Workspaces: every request may send an `X-Workspace` header (the UI sends
a random id per browser session). Uploads are visible only to their
workspace; the bundled samples are visible to all and read-only.

Run from the project root:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
Interactive docs: http://127.0.0.1:8000/docs
"""

import os
import re
import sys
import threading
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Some log lines (and PDF-derived text) contain non-ASCII characters.
# On Windows the default console encoding is cp1252, which raises
# UnicodeEncodeError when those lines are printed during a request. Force
# UTF-8 on stdout/stderr so logging never crashes an endpoint.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.rag_pipeline import process_pdf
from backend.embedder import index_document, index_sample
from backend.store import get_library, SAMPLES_WORKSPACE
from backend.answer_engine import generate_answer
from backend.utils.file_handler import (
    save_uploaded_file,
    get_upload_path,
    CONFIDENCE_THRESHOLD,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    GROQ_FALLBACK_MODELS,
    MAX_UPLOAD_MB,
    MAX_DOCS_PER_WORKSPACE,
    SEED_SAMPLES,
    SAMPLES_DIR,
)

VERSION = "2.0.0"
DEFAULT_WORKSPACE = "default"
_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_seeding = threading.Event()


# ──────────────────────────────────────────────
# SAMPLE LIBRARY
# ──────────────────────────────────────────────

def seed_samples():
    """Index the bundled sample PDFs into the shared, read-only workspace."""
    _seeding.set()
    try:
        library = get_library()
        for pdf in sorted(SAMPLES_DIR.glob("*.pdf")):
            if library.find(pdf.name, SAMPLES_WORKSPACE):
                continue
            try:
                index_sample(pdf, SAMPLES_WORKSPACE, SAMPLES_DIR / "embeddings")
            except Exception as e:
                print(f"[!] Could not index sample {pdf.name}: {e}")
    finally:
        _seeding.clear()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if SEED_SAMPLES:
        # In the background, so the API answers health checks right away.
        threading.Thread(target=seed_samples, daemon=True).start()
    yield


# ──────────────────────────────────────────────
# APP SETUP
# ──────────────────────────────────────────────

app = FastAPI(
    title="Citewise API",
    description="Grounded question answering across your documents, with page-level citations.",
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# MODELS
# ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    # Documents to search; omitted or null means every visible document.
    document_ids: Optional[List[str]] = None


class SourceItem(BaseModel):
    document_id: str
    source: str
    page: int
    relevance_pct: int
    excerpt: str


class DocumentRef(BaseModel):
    id: str
    filename: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    found: bool
    confidence_pct: int
    sources: List[SourceItem]
    documents: List[DocumentRef] = []
    model: Optional[str] = None
    cached: bool = False
    citations_corrected: int = 0
    error: Optional[str] = None


class DocumentItem(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    sample: bool


class UploadResponse(DocumentItem):
    chunks_created: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    confidence_threshold: float
    embedding_model: str
    llm_models: List[str]
    documents: int
    indexing_samples: bool


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def _workspace(value: Optional[str]) -> str:
    if not value:
        return DEFAULT_WORKSPACE
    if not _WORKSPACE_RE.match(value) or value == SAMPLES_WORKSPACE:
        raise HTTPException(status_code=400, detail="Invalid X-Workspace header.")
    return value


def _doc_item(doc: dict) -> dict:
    return {k: doc[k] for k in ("id", "filename", "pages", "chunks", "sample")}


# ──────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check(x_workspace: Optional[str] = Header(None)):
    """Status, active settings (so the UI shows the threshold the backend enforces) and library size."""
    return {
        "status": "ok",
        "version": VERSION,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "embedding_model": EMBEDDING_MODEL,
        "llm_models": [GROQ_MODEL] + GROQ_FALLBACK_MODELS,
        "documents": len(get_library().list(_workspace(x_workspace))),
        "indexing_samples": _seeding.is_set(),
    }


@app.get("/documents", response_model=List[DocumentItem])
def list_documents(x_workspace: Optional[str] = Header(None)):
    """Your uploads (newest first), then the shared sample documents."""
    return [_doc_item(d) for d in get_library().list(_workspace(x_workspace))]


@app.post("/documents", response_model=UploadResponse)
@app.post("/upload", response_model=UploadResponse, include_in_schema=False)
def upload_document(file: UploadFile = File(...), x_workspace: Optional[str] = Header(None)):
    """
    Upload a PDF and add it to the library.

    A file with the same name in your workspace is replaced. A plain
    (non-async) endpoint on purpose: FastAPI runs it in a worker thread, so
    CPU-heavy embedding doesn't block other requests.
    """
    workspace = _workspace(x_workspace)
    library = get_library()

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported. Please upload a .pdf file.")

    file_bytes = file.file.read()
    if len(file_bytes) == 0:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"File too large. Maximum size is {MAX_UPLOAD_MB} MB.")

    filename = os.path.basename(file.filename)
    if (library.count(workspace) >= MAX_DOCS_PER_WORKSPACE
            and not library.find(filename, workspace)):
        raise HTTPException(
            400, f"Library limit reached ({MAX_DOCS_PER_WORKSPACE} documents). Remove one first."
        )

    try:
        path = save_uploaded_file(file_bytes, filename, workspace)
        chunks = process_pdf(path)
    except Exception as e:
        raise HTTPException(500, f"Failed to process PDF: {e}")

    if not chunks:
        raise HTTPException(
            422, "Could not extract text from PDF. The file may be scanned or image-based."
        )

    try:
        doc = index_document(chunks, filename, workspace)
    except Exception as e:
        raise HTTPException(500, f"Failed to build index: {e}")

    return {
        **_doc_item(doc),
        "chunks_created": doc["chunks"],
        "message": f"Added '{filename}' to your library ({doc['chunks']} passages).",
    }


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, x_workspace: Optional[str] = Header(None)):
    """Remove one of your documents. Sample documents are read-only."""
    workspace = _workspace(x_workspace)
    library = get_library()
    doc = library.get(doc_id)
    if doc is None or doc["workspace"] not in (workspace, SAMPLES_WORKSPACE):
        raise HTTPException(404, "Document not found.")
    if doc["workspace"] == SAMPLES_WORKSPACE:
        raise HTTPException(403, "Sample documents can't be removed.")
    library.remove(doc_id)
    # Delete the stored PDF too: nothing of a removed upload is kept.
    try:
        os.remove(get_upload_path(doc["filename"], workspace))
    except OSError:
        pass
    return {"deleted": doc_id}


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest, x_workspace: Optional[str] = Header(None)):
    """
    Ask a question across your documents (or the subset in document_ids).

    Returns a grounded answer with [document, page] citations, the
    retrieval confidence, the supporting passages and the documents cited.
    Refuses (found=false) when the documents don't contain the answer.
    """
    question = (request.question or "").strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty.")
    if len(question) > 500:
        raise HTTPException(400, "Question too long. Maximum 500 characters.")

    workspace = _workspace(x_workspace)
    visible = {d["id"] for d in get_library().list(workspace)}
    if request.document_ids is None:
        doc_ids = list(visible)
    else:
        doc_ids = [d for d in request.document_ids if d in visible]
        unknown = set(request.document_ids) - visible
        if unknown:
            raise HTTPException(404, f"Unknown document id(s): {', '.join(sorted(unknown))}")

    try:
        result = generate_answer(question, doc_ids)
    except Exception as e:
        raise HTTPException(500, f"Failed to generate answer: {e}")

    return {k: result.get(k) for k in
            ("question", "answer", "found", "confidence_pct", "sources", "documents",
             "model", "cached", "error")} | {"citations_corrected": result.get("citations_corrected", 0)}
