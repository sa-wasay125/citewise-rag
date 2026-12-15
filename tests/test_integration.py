"""
tests/test_integration.py
-------------------------
Integration and edge-case tests for the Sourcewise API.

Runs the real FastAPI app in-process via TestClient over the full RAG
pipeline (PDF -> chunks -> embeddings -> FAISS library -> retrieve -> LLM),
against a temporary library (see conftest.py), never your real one.

Run from the project root:
    pytest -v

Retrieval and validation assertions are deterministic. Assertions that
depend on the Groq LLM are skipped if the call returns an error (missing
key, rate limit), so the suite still verifies the pipeline end to end.
"""

import io
import os

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.main import app
from backend.embedder import index_document
from backend.rag_pipeline import process_pdf
from backend.store import SAMPLES_WORKSPACE
from backend.utils.file_handler import (
    CONFIDENCE_THRESHOLD, MAX_UPLOAD_MB, SAMPLES_DIR, get_upload_path,
)

HEALTH = SAMPLES_DIR / "health_insurance_policy.pdf"
TRAVEL = SAMPLES_DIR / "travel_insurance_policy.pdf"
AGREEMENT = SAMPLES_DIR / "services_agreement.pdf"
THRESHOLD_PCT = int(CONFIDENCE_THRESHOLD * 100)
WS = {"X-Workspace": "test-alice"}
OTHER = {"X-Workspace": "test-bob"}


# ──────────────────────────────────────────────
# FIXTURES
# ──────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _upload(client, path, headers=WS):
    with open(path, "rb") as f:
        return client.post("/documents", headers=headers,
                           files={"file": (path.name, f.read(), "application/pdf")})


@pytest.fixture(scope="module")
def library(client):
    """Alice's library: the health and travel policies. Returns {filename: doc}."""
    docs = {}
    for path in (HEALTH, TRAVEL):
        r = _upload(client, path)
        assert r.status_code == 200, r.text
        docs[path.name] = r.json()
    return docs


def _ask(client, question, ids=None, headers=WS):
    payload = {"question": question}
    if ids is not None:
        payload["document_ids"] = ids
    r = client.post("/query", json=payload, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _skip_if_llm_error(body):
    if body.get("error"):
        pytest.skip(f"LLM unavailable, retrieval verified only: {body['error']}")


def _blank_pdf_bytes() -> bytes:
    """A structurally valid PDF with a page but no extractable text."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ──────────────────────────────────────────────
# HEALTH
# ──────────────────────────────────────────────
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["confidence_threshold"] == CONFIDENCE_THRESHOLD
    assert body["embedding_model"]


# ──────────────────────────────────────────────
# UPLOAD — edge cases (all rejected before indexing)
# ──────────────────────────────────────────────
def test_upload_rejects_non_pdf(client):
    r = client.post("/documents", headers=WS, files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "pdf" in r.json()["detail"].lower()


def test_upload_rejects_empty_file(client):
    r = client.post("/documents", headers=WS, files={"file": ("empty.pdf", b"", "application/pdf")})
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_upload_rejects_oversized_file(client):
    big = b"%PDF-1.4\n" + b"0" * (MAX_UPLOAD_MB * 1024 * 1024 + 1)
    r = client.post("/documents", headers=WS, files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 400
    assert "large" in r.json()["detail"].lower()


def test_upload_rejects_textless_pdf(client):
    r = client.post("/documents", headers=WS,
                    files={"file": ("blank.pdf", _blank_pdf_bytes(), "application/pdf")})
    assert r.status_code == 422
    assert "extract" in r.json()["detail"].lower()


def test_rejects_invalid_workspace(client):
    assert client.get("/documents", headers={"X-Workspace": "../etc"}).status_code == 400
    assert client.get("/documents", headers={"X-Workspace": SAMPLES_WORKSPACE}).status_code == 400


# ──────────────────────────────────────────────
# LIBRARY
# ──────────────────────────────────────────────
def test_library_lists_uploaded_documents(client, library):
    names = {d["filename"] for d in client.get("/documents", headers=WS).json()}
    assert {HEALTH.name, TRAVEL.name} <= names
    assert library[HEALTH.name]["chunks_created"] >= 100   # 27-page policy
    assert library[HEALTH.name]["pages"] == 27


def test_workspaces_are_isolated(client, library):
    assert client.get("/documents", headers=OTHER).json() == []
    body = _ask(client, "What is the grace period for premium payment?", headers=OTHER)
    assert body["found"] is False and body["sources"] == []


def test_reupload_replaces_document(client, library):
    before = len(client.get("/documents", headers=WS).json())
    assert _upload(client, TRAVEL).status_code == 200
    docs = client.get("/documents", headers=WS).json()
    assert len(docs) == before
    library[TRAVEL.name] = next(d for d in docs if d["filename"] == TRAVEL.name)


def test_delete_document(client, library):
    doc = _upload(client, AGREEMENT).json()
    assert client.delete(f"/documents/{doc['id']}", headers=OTHER).status_code == 404
    stored = get_upload_path(AGREEMENT.name, WS["X-Workspace"])
    assert os.path.exists(stored)
    assert client.delete(f"/documents/{doc['id']}", headers=WS).status_code == 200
    assert not os.path.exists(stored)  # the PDF itself is deleted too
    names = {d["filename"] for d in client.get("/documents", headers=WS).json()}
    assert AGREEMENT.name not in names
    # The remaining documents still search correctly after the rebuild.
    body = _ask(client, "What is the ambulance expense limit?")
    assert body["confidence_pct"] >= THRESHOLD_PCT


def test_samples_are_shared_and_read_only(client):
    doc = index_document(process_pdf(str(AGREEMENT)), AGREEMENT.name, SAMPLES_WORKSPACE)
    for headers in (WS, OTHER):
        names = {d["filename"] for d in client.get("/documents", headers=headers).json()}
        assert AGREEMENT.name in names
    assert client.delete(f"/documents/{doc['id']}", headers=WS).status_code == 403


# ──────────────────────────────────────────────
# QUERY — validation
# ──────────────────────────────────────────────
@pytest.mark.parametrize("payload,status", [
    ({"question": ""}, 400),
    ({"question": "   "}, 400),
    ({"question": "x" * 501}, 400),
    ({}, 422),
    ({"question": "What is covered?", "document_ids": ["nope"]}, 404),
])
def test_query_validation(client, payload, status):
    assert client.post("/query", json=payload, headers=WS).status_code == status


# ──────────────────────────────────────────────
# QUERY — hallucination gate (deterministic, no LLM call)
# ──────────────────────────────────────────────
def test_offtopic_is_refused(client, library):
    body = _ask(client, "Who is the CEO of Apple?")
    assert body["found"] is False
    assert body["confidence_pct"] < THRESHOLD_PCT
    assert body["sources"] == []
    assert "not found" in body["answer"].lower()


# ──────────────────────────────────────────────
# QUERY — grounded, scoped and cross-document
# ──────────────────────────────────────────────
def test_answer_cites_the_right_document(client, library):
    body = _ask(client, "What is the grace period for premium payment?")
    assert body["confidence_pct"] >= THRESHOLD_PCT
    _skip_if_llm_error(body)
    assert body["found"] is True
    assert {s["source"] for s in body["sources"]} == {HEALTH.name}
    assert "15 days" in body["answer"]
    assert "p. 3" in body["answer"]  # the grace-period definition is on page 3


def test_scope_limits_the_search(client, library):
    travel_id = library[TRAVEL.name]["id"]
    body = _ask(client, "What is the emergency dental treatment limit?", ids=[travel_id])
    assert all(s["document_id"] == travel_id for s in body["sources"])
    _skip_if_llm_error(body)
    assert body["found"] is True
    assert "500" in body["answer"]


def test_cross_document_question(client, library):
    body = _ask(client, "How do I make a claim under each policy, and by when?")
    assert body["confidence_pct"] >= THRESHOLD_PCT
    _skip_if_llm_error(body)
    assert body["found"] is True
    assert {d["filename"] for d in body["documents"]} == {HEALTH.name, TRAVEL.name}


def test_broad_question_is_answered(client, library):
    body = _ask(client, "What are the main exclusions?", ids=[library[HEALTH.name]["id"]])
    assert body["confidence_pct"] >= THRESHOLD_PCT
    _skip_if_llm_error(body)
    assert body["found"] is True
    assert body["sources"]
    assert len(body["answer"]) > 100


def test_query_response_schema(client, library):
    body = _ask(client, "What is covered under room rent?")
    for key in ("question", "answer", "found", "confidence_pct", "sources", "documents"):
        assert key in body
    for s in body["sources"]:
        assert {"document_id", "source", "page", "relevance_pct", "excerpt"} <= s.keys()
