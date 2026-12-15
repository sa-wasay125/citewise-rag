"""
retriever.py
------------
Retrieval stage: finds the passages a question should be answered from.

  - Searches every document in scope (one, several, or the whole library),
    taking the top-K passages *per document* so a large document cannot
    crowd out a small one.
  - Gate 1: passages below CONFIDENCE_THRESHOLD are not evidence. If none
    clear it, the question is refused without an LLM call.
  - Document selection, decided on the user's own question:
      * if the question names documents ("the travel policy", "the
        services agreement"), only those are searched;
      * otherwise a document joins the answer only if its best passage
        scores within DOC_MARGIN of the best passage overall, so a
        question about one document isn't padded with loosely related
        text from the others.
  - expand_context() widens the evidence with passages found by
    document-style rephrasings (query expansion), within the selected
    documents only.
  - Passages are interleaved across documents (best first, round-robin)
    up to MAX_CONTEXT_CHUNKS and labelled [Document N | Page P] for the LLM.
"""

import os
import re
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List

from backend.embedder import embed_query
from backend.store import get_library
from backend.utils.file_handler import (
    CONFIDENCE_THRESHOLD, TOP_K, MAX_CONTEXT_CHUNKS, DOC_MARGIN,
)


# Filename words too generic to identify a document on their own.
_GENERIC = {
    "policy", "policies", "document", "documents", "file", "final", "copy",
    "version", "draft", "scan", "new", "old", "the", "and", "for", "with",
}


def named_documents(question: str, doc_ids: List[str]) -> List[str]:
    """
    Documents the question refers to by name.

    A document is named when the question contains a distinctive word of its
    file name: at least 4 letters, not generic, and shared by fewer than
    half of the documents in scope ("travel" in travel_insurance_policy.pdf).
    """
    library = get_library()
    words = {d: {w for w in re.split(r"[^a-z]+", os.path.splitext(
                 (library.get(d) or {}).get("filename", ""))[0].lower())
                 if len(w) >= 4 and w not in _GENERIC}
             for d in doc_ids}
    asked = set(re.split(r"[^a-z]+", question.lower()))
    limit = max(1, (len(doc_ids) - 1) // 2) if len(doc_ids) > 2 else 1
    named = []
    for d, ws in words.items():
        hits = [w for w in ws & asked if sum(w in o for o in words.values()) <= limit]
        if hits:
            named.append(d)
    return named if len(named) < len(doc_ids) else []


def retrieve(
    query: str,
    doc_ids: List[str],
    top_k: int = TOP_K,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Search `doc_ids` for `query`.

    Returns {query, found, top_score, results, documents, doc_ids, context,
    reason}. `documents` lists the documents the answer may draw on, in
    label order: [{"label": 1, "id", "filename"}].
    """
    if not query or not query.strip():
        return _empty_result(query, "Empty query")
    if not doc_ids:
        return _empty_result(query, "No documents selected. Upload a PDF or pick one from the library.")

    try:
        hits = get_library().search(embed_query(query), doc_ids, top_k)
    except RuntimeError as e:  # e.g. library built with another embedding model
        return _empty_result(query, str(e))

    named = named_documents(query, doc_ids) if len(doc_ids) > 1 else []
    if named:
        hits = [h for h in hits if h["doc_id"] in named]

    if not hits:
        return _empty_result(query, "The selected documents are empty.")

    top_score = hits[0]["score"]
    evidence = [h for h in hits if h["score"] >= confidence_threshold]
    if not evidence:
        result = _empty_result(
            query,
            f"Best match score {top_score:.2f} is below confidence threshold {confidence_threshold}",
        )
        result["top_score"] = top_score
        return result

    # Keep documents whose best passage is close to the overall best.
    best_per_doc: Dict[str, float] = {}
    for h in evidence:
        best_per_doc.setdefault(h["doc_id"], h["score"])
    if named:
        selected = list(best_per_doc)
    else:
        selected = [d for d, s in best_per_doc.items() if s >= top_score - DOC_MARGIN]
    evidence = [h for h in evidence if h["doc_id"] in selected]

    return _package(query, top_score, evidence, selected)


def expand_context(
    primary: Dict[str, Any],
    extra_queries: List[str],
    top_k: int = TOP_K,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Widen a successful retrieve() result with passages found by extra
    search queries (rephrasings of the user's question).

    Broad questions ("what is covered?") match vaguely related text, so the
    passages that really answer them can rank below the top-K. Searching
    with a few document-style rephrasings and merging the hits fixes that.
    Only the documents already selected are searched, every merged passage
    must clear the threshold, a passage found twice keeps its best score,
    and top_score stays that of the user's own question.
    """
    if not primary.get("found") or not extra_queries:
        return primary

    library = get_library()
    best: Dict[int, Dict[str, Any]] = {h["row"]: h for h in primary["results"]}
    for q in extra_queries:
        try:
            hits = library.search(embed_query(q), primary["doc_ids"], top_k)
        except RuntimeError:
            continue
        for h in hits:
            if h["score"] >= confidence_threshold and (
                h["row"] not in best or h["score"] > best[h["row"]]["score"]
            ):
                best[h["row"]] = h

    return _package(primary["query"], primary["top_score"], list(best.values()), primary["doc_ids"])


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def _interleave(hits: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    """Best-first round-robin across documents, capped at `cap` passages."""
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for h in sorted(hits, key=lambda h: h["score"], reverse=True):
        by_doc.setdefault(h["doc_id"], []).append(h)
    queues = list(by_doc.values())  # already ordered by each doc's best score
    picked: List[Dict[str, Any]] = []
    while len(picked) < cap and any(queues):
        for q in queues:
            if q and len(picked) < cap:
                picked.append(q.pop(0))
    return picked


def _package(query: str, top_score: float, hits: List[Dict[str, Any]], doc_ids: List[str]) -> Dict[str, Any]:
    results = _interleave(hits, MAX_CONTEXT_CHUNKS)

    # Number documents 1..n in order of their best passage.
    labels: Dict[str, int] = {}
    for r in results:
        labels.setdefault(r["doc_id"], len(labels) + 1)
    library = get_library()
    documents = [
        {"label": n, "id": d, "filename": (library.get(d) or {}).get("filename", "document")}
        for d, n in labels.items()
    ]
    for r in results:
        r["label"] = labels[r["doc_id"]]

    return {
        "query": query,
        "found": True,
        "top_score": top_score,
        "results": results,
        "documents": documents,
        "doc_ids": doc_ids,
        "context": _build_context(results, documents),
        "reason": None,
    }


def _build_context(results: List[Dict[str, Any]], documents: List[Dict[str, Any]]) -> str:
    """
    Format passages for the LLM, grouped by document and in page order:

        DOCUMENT 1: travel_insurance_policy.pdf

        [Document 1 | Page 2]
        <passage text>
    """
    parts = []
    for doc in documents:
        parts.append(f"DOCUMENT {doc['label']}: {doc['filename']}")
        mine = sorted((r for r in results if r["label"] == doc["label"]),
                      key=lambda r: (r["page_number"], r["chunk_index"]))
        for r in mine:
            parts.append(f"[Document {doc['label']} | Page {r['page_number']}]\n{r['text']}")
    return "\n\n".join(parts)


def _empty_result(query: str, reason: str = "") -> Dict[str, Any]:
    """A retrieve()-shaped result for the "nothing usable found" case."""
    return {
        "query": query,
        "found": False,
        "top_score": 0.0,
        "results": [],
        "documents": [],
        "doc_ids": [],
        "context": "",
        "reason": reason,
    }


def format_sources(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Passages as returned by the API: document, page, match and an excerpt."""
    sources = []
    for r in sorted(results, key=lambda r: r["score"], reverse=True):
        text = r["text"].lstrip(".,;: ")
        sources.append({
            "document_id": r["doc_id"],
            "source": r["source"],
            "page": r["page_number"],
            "relevance_pct": int(r["score"] * 100),
            "excerpt": text[:240] + "…" if len(text) > 240 else text,
        })
    return sources
