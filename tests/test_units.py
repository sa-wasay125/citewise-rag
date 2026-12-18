"""
tests/test_units.py
-------------------
Fast unit tests for the pure helpers behind retrieval, citations and the
hallucination gate, plus the document store with synthetic vectors.
"""

import numpy as np

from backend.rag_pipeline import clean_text
from backend.answer_engine import (
    NOT_FOUND, _cited, _cited_pages, _is_not_found_response, _readable_citations,
    _supporting, _tidy, _normalise, _verify_citations, _best_supported,
)
from backend.retriever import _interleave
from backend.store import Library


# ──────────────────────────────────────────────
# TEXT CLEANING
# ──────────────────────────────────────────────
def test_clean_text_rejoins_letter_spaced_headings():
    raw = "S O F T W A R E  D E V E L O P E R S  &  C O N S U L T A N T S"
    assert clean_text(raw) == "SOFTWARE DEVELOPERS & CONSULTANTS"


def test_clean_text_leaves_normal_text_alone():
    raw = "Plan A covers 2 adults and 1 child.\nSee page 3."
    assert clean_text(raw) == "Plan A covers 2 adults and 1 child. See page 3."


# ──────────────────────────────────────────────
# GATE 2 — refusal detection
# ──────────────────────────────────────────────
def test_exact_refusal_is_detected():
    assert _is_not_found_response(NOT_FOUND)
    assert _is_not_found_response(f'"{NOT_FOUND}"')


def test_short_paraphrased_refusal_is_detected():
    assert _is_not_found_response("The excerpts do not contain this information.")


def test_partial_answer_is_not_a_refusal():
    answer = ("The policy covers in-patient hospitalisation, day-care procedures and "
              "ambulance charges up to Rs 1,500 [1, p. 7]. The exact room-rent cap is "
              "not specified in the document excerpts provided.")
    assert not _is_not_found_response(answer)


# ──────────────────────────────────────────────
# CITATIONS
# ──────────────────────────────────────────────
def test_citations_are_parsed_per_document():
    answer = "Claims within 30 days [2, p. 3]. Grace period 15 days [1, pp. 3-4; 2, p. 1]."
    assert _cited(answer) == {(2, 3), (1, 3), (1, 4), (2, 1)}


def test_single_document_page_fallback():
    assert _cited_pages("Covered (Page 6) and (Pages 7, 9).") == [6, 7, 9]
    assert _cited("Covered (Page 6).") == set()
    assert _cited_pages("No citations here.") == []


def test_citations_are_made_readable():
    docs = [{"label": 1, "filename": "health.pdf"}, {"label": 2, "filename": "travel.pdf"}]
    out = _readable_citations("A [1, p. 6]. B [1, p. 6; 2, pp. 2-3]. C [9, p. 1].", docs)
    assert out == "A [health, p. 6]. B [health, p. 6; travel, pp. 2, 3]. C [9, p. 1]."
    one = [{"label": 1, "filename": "quote.pdf"}]
    assert _readable_citations("Total [1, p. 2].", one) == "Total [p. 2]."


# ──────────────────────────────────────────────
# RETRIEVAL HELPERS
# ──────────────────────────────────────────────
def test_interleave_shares_slots_across_documents():
    hits = ([{"doc_id": "a", "score": 0.9 - i / 100} for i in range(6)]
            + [{"doc_id": "b", "score": 0.6 - i / 100} for i in range(2)])
    picked = _interleave(hits, cap=4)
    assert [h["doc_id"] for h in picked] == ["a", "b", "a", "b"]


# ──────────────────────────────────────────────
# DOCUMENT STORE
# ──────────────────────────────────────────────
def _vectors(n, seed):
    v = np.random.default_rng(seed).normal(size=(n, 8)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _meta(n, name):
    return [{"text": f"{name} {i}", "source": name, "page_number": i + 1, "chunk_index": i}
            for i in range(n)]


def test_store_add_search_remove(tmp_path):
    lib = Library(str(tmp_path / "i.faiss"), str(tmp_path / "s.pkl"))
    va, vb = _vectors(5, 1), _vectors(3, 2)
    a = lib.add("a.pdf", "ws", va, _meta(5, "a.pdf"), pages=5)
    b = lib.add("b.pdf", "ws", vb, _meta(3, "b.pdf"), pages=3)

    # Scoped search only returns the requested document; exact match scores 1.
    hits = lib.search(vb[1], [b["id"]], top_k=2)
    assert {h["doc_id"] for h in hits} == {b["id"]}
    assert hits[0]["text"] == "b.pdf 1" and abs(hits[0]["score"] - 1) < 1e-5

    # Per-document top-k: both documents contribute.
    hits = lib.search(va[0], [a["id"], b["id"]], top_k=2)
    assert len(hits) == 4

    # Removing a document keeps the others searchable, and persists.
    assert lib.remove(a["id"])
    again = Library(str(tmp_path / "i.faiss"), str(tmp_path / "s.pkl"))
    assert [d["filename"] for d in again.list("ws")] == ["b.pdf"]
    assert again.search(vb[2], [b["id"]], top_k=1)[0]["text"] == "b.pdf 2"


def test_store_replaces_same_filename_and_isolates_workspaces(tmp_path):
    lib = Library(str(tmp_path / "i.faiss"), str(tmp_path / "s.pkl"))
    lib.add("a.pdf", "ws1", _vectors(4, 1), _meta(4, "a.pdf"), pages=4)
    lib.add("a.pdf", "ws1", _vectors(2, 2), _meta(2, "a.pdf"), pages=2)
    lib.add("a.pdf", "ws2", _vectors(3, 3), _meta(3, "a.pdf"), pages=3)
    assert [d["chunks"] for d in lib.list("ws1")] == [2]
    assert [d["chunks"] for d in lib.list("ws2")] == [3]
    assert lib.index.ntotal == 5


# ──────────────────────────────────────────────
# NAMED DOCUMENTS
# ──────────────────────────────────────────────
def test_named_documents(monkeypatch):
    from backend import retriever

    docs = {"h": "health_insurance_policy.pdf", "t": "travel_insurance_policy.pdf",
            "a": "services_agreement.pdf", "q": "AL FALAJ QUOTATION (2).pdf"}

    class FakeLibrary:
        def get(self, d):
            return {"filename": docs[d]}

    monkeypatch.setattr(retriever, "get_library", lambda: FakeLibrary())
    ids = list(docs)
    assert retriever.named_documents("Compare the travel policy and the services agreement", ids) == ["t", "a"]
    assert retriever.named_documents("What are the waiting periods in the health policy?", ids) == ["h"]
    assert retriever.named_documents("What does each policy cover?", ids) == []
    assert retriever.named_documents("What is the total in the quotation?", ids) == ["q"]


# ──────────────────────────────────────────────
# SOURCES BEHIND AN ANSWER
# ──────────────────────────────────────────────
def test_only_supporting_passages_are_kept():
    answer = "Ambulance expenses are covered up to INR 1500 per policy period [1, p. 7]."
    passages = [
        {"row": 0, "label": 1, "page_number": 7,
         "text": "8. Ambulance Expenses: 1% of Sum Insured per Policy period up to a maximum of INR 1500."},
        {"row": 1, "label": 1, "page_number": 7,
         "text": "13. Free medical check-up: for every four claim-free consecutive years the insurer may arrange a check-up."},
    ]
    assert [r["row"] for r in _supporting(passages, answer)] == [0]


def test_boilerplate_words_do_not_count_as_support():
    answer = "Ambulance expenses are covered up to INR 1,500 per policy period [2, p. 7]."
    boiler = "The insured person and the policy period are subject to the sum insured under this policy."
    passages = [
        {"row": 0, "label": 2, "page_number": 7, "text": "Ambulance Expenses up to INR 1,500 per policy period."},
        {"row": 1, "label": 2, "page_number": 7, "text": "Day care expenses need prior approval under the policy period."},
    ]
    corpus = passages + [{"row": i, "label": 1, "page_number": 1, "text": boiler} for i in range(2, 8)]
    assert [r["row"] for r in _supporting(passages, answer, corpus)] == [0]


def test_tidy_names_documents():
    docs = [{"label": 1, "filename": "travel_insurance_policy.pdf"},
            {"label": 2, "filename": "health.pdf"}]
    assert _tidy("**travel_insurance_policy.pdf**: covered", docs) == "**travel_insurance_policy**: covered"
    assert _tidy("**Health Policy (Document 2)** pays", docs) == "**Health Policy** pays"
    assert _tidy("As Document 1 says", docs) == "As travel_insurance_policy says"
    assert _tidy("**15 days**[p. 3] and x[health, pp. 2, 3]", docs) == "**15 days** [p. 3] and x [health, pp. 2, 3]"


def test_normalise_unifies_model_output():
    raw = "<think>hidden</think>Grace period is 15 days\u3010" + "1, p.\u202f3\u3011."
    assert _normalise(raw) == "Grace period is 15 days[1, p. 3]."


def test_repeated_question_is_served_from_cache(monkeypatch):
    from backend import answer_engine

    calls = []
    monkeypatch.setattr(answer_engine, "_generate",
                        lambda q, ids: calls.append(q) or {"question": q, "answer": "A", "error": None})
    answer_engine._cache.clear()
    first = answer_engine.generate_answer("What is covered?", ["b", "a"])
    second = answer_engine.generate_answer("what is   COVERED?", ["a", "b"])
    assert calls == ["What is covered?"]
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["question"] == "what is   COVERED?"


def test_wrong_citation_page_is_corrected():
    results = [
        {"row": 0, "label": 1, "page_number": 1,
         "text": "Emergency medical evacuation and repatriation USD 250,000 per insured person."},
        {"row": 1, "label": 1, "page_number": 3,
         "text": "General exclusions: we will not pay any claim arising from a pre-existing condition."},
        {"row": 2, "label": 2, "page_number": 7,
         "text": "Ambulance expenses up to INR 1500 per policy period."},
    ]
    answer = ("Emergency medical evacuation is covered up to USD 250,000 [1, p. 3].\n"
              "Ambulance up to INR 1,500 [2, p. 7].")
    fixed, n = _verify_citations(answer, results)
    assert n == 1
    assert fixed == ("Emergency medical evacuation is covered up to USD 250,000 [1, p. 1].\n"
                     "Ambulance up to INR 1,500 [2, p. 7].")


def test_correct_citations_are_left_alone():
    results = [
        {"row": 0, "label": 1, "page_number": 13, "text": "Notify the insurer within 48 hours of hospitalisation."},
        {"row": 1, "label": 1, "page_number": 14, "text": "Submit the claim form with original bills and receipts."},
    ]
    answer = "Notify within 48 hours [1, p. 13]. Send original bills [1, p. 14]."
    assert _verify_citations(answer, results) == (answer, 0)


def test_reference_list_citations_are_not_rewritten():
    results = [
        {"row": 0, "label": 1, "page_number": 13, "text": "Post hospitalisation claims within 15 days of treatment completion."},
        {"row": 1, "label": 1, "page_number": 14, "text": "Document list for claim submission: claim form, original bills, receipts."},
    ]
    answer = "(References: [1, p. 14] for the required documents; [1, p. 13] for post-hospitalisation timing.)"
    assert _verify_citations(answer, results) == (answer, 0)


def test_uncited_answer_keeps_only_supporting_passages():
    results = [
        {"row": 0, "label": 1, "page_number": 2, "text": "TECHNICAL SKILLS: LangChain, LangGraph, FastAPI, Docker, Kubernetes."},
        {"row": 1, "label": 2, "page_number": 5, "text": "Proposer means the person furnishing complete details for the policy."},
    ]
    answer = "Skills include LangChain, LangGraph, FastAPI and Docker (resume, p. 2)."
    assert [r["row"] for r in _best_supported(answer, results)] == [0]


def test_sample_cache_used_and_stale_cache_rebuilt(tmp_path):
    import shutil
    import numpy as np
    from backend.embedder import index_sample, _sample_cache_key
    from backend.utils.file_handler import SAMPLES_DIR

    pdf = tmp_path / "services_agreement.pdf"
    shutil.copy(SAMPLES_DIR / "services_agreement.pdf", pdf)
    cache_dir = tmp_path / "embeddings"

    first = index_sample(pdf, "test-cache", cache_dir)          # builds the cache
    cache = cache_dir / "services_agreement.npz"
    with np.load(cache) as data:
        assert str(data["key"]) == _sample_cache_key(pdf)

    with np.load(cache) as data:                                  # make it stale
        parts = dict(data)
    parts["key"] = np.array("stale")
    np.savez_compressed(cache, **parts)

    second = index_sample(pdf, "test-cache", cache_dir)          # ignores and rebuilds
    assert second["chunks"] == first["chunks"]
    with np.load(cache) as data:
        assert str(data["key"]) == _sample_cache_key(pdf)


def test_rate_limited_model_is_skipped_without_waiting(monkeypatch):
    import time
    import httpx
    from types import SimpleNamespace
    from groq import RateLimitError
    import backend.answer_engine as ae

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    limited = RateLimitError("rate limited", body=None,
                             response=httpx.Response(429, headers={"retry-after": "45"}, request=request))
    calls = []

    def create(model, **_):
        calls.append(model)
        if model == ae.MODELS[0]:
            raise limited
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok [1, p. 2]"))])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(ae, "_client", fake)
    monkeypatch.setattr(time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("must not wait")))

    text, model = ae._chat("prompt", max_tokens=10, temperature=0)
    assert (text, model) == ("ok [1, p. 2]", ae.MODELS[1])
    assert calls == ae.MODELS[:2]


def test_figure_on_another_page_is_added_to_the_citation():
    # The figure comes from the schedule (p. 1), the condition from the wording (p. 2).
    results = [
        {"row": 0, "label": 1, "page_number": 1,
         "text": "Schedule of benefits: Trip cancellation and curtailment USD 5,000. Baggage USD 2,500."},
        {"row": 1, "label": 1, "page_number": 2,
         "text": "Cancellation cover starts on the date you buy this policy. You must notify the travel provider."},
    ]
    answer = ("Trip cancellation and curtailment up to USD 5,000; cover starts on the purchase "
              "date and you must notify the travel provider [1, p. 2].")
    fixed, n = _verify_citations(answer, results)
    assert n == 1
    assert fixed.endswith("[1, p. 1; 1, p. 2].")
    # Displayed as one reference with both pages.
    from backend.answer_engine import _readable_citations
    assert _readable_citations(fixed, [{"label": 1, "filename": "travel.pdf"},
                                       {"label": 2, "filename": "other.pdf"}]).endswith("[travel, pp. 1, 2].")


def test_figure_already_on_cited_page_needs_no_change():
    results = [
        {"row": 0, "label": 1, "page_number": 1, "text": "Dental treatment limit USD 500 per person."},
        {"row": 1, "label": 1, "page_number": 2, "text": "Emergency dental treatment for sudden pain is covered up to USD 500."},
    ]
    answer = "Emergency dental treatment for sudden pain is covered up to USD 500 [1, p. 2]."
    assert _verify_citations(answer, results) == (answer, 0)


def test_bare_page_citation_names_the_document_when_several_were_searched():
    from backend.answer_engine import _readable_citations
    docs = [{"label": 1, "filename": "health_insurance_policy.pdf"}]
    answer = "The grace period is 15 days [p. 3]."
    assert _readable_citations(answer, docs, name_documents=True) == \
        "The grace period is 15 days [health_insurance_policy, p. 3]."
    assert _readable_citations(answer, docs, name_documents=False) == answer
    assert _readable_citations("15 days [1, p. 3].", docs, name_documents=False) == "15 days [p. 3]."


def test_non_english_questions_are_detected():
    from backend.answer_engine import _looks_non_english
    assert _looks_non_english("¿Cuál es el periodo de gracia para el pago de la prima?")
    assert _looks_non_english("Wie lange ist die Wartezeit?")
    assert not _looks_non_english("What is the grace period?")
    assert not _looks_non_english("Who is the CEO of Apple?")
    assert not _looks_non_english("grace period")          # too short to tell
    assert not _looks_non_english("Summarise the services agreement")


def test_document_name_is_not_repeated_and_symbols_are_plain():
    from backend.answer_engine import _tidy, _normalise
    docs = [{"label": 1, "filename": "health.pdf"}, {"label": 2, "filename": "services_agreement.pdf"}]
    assert _tidy("**Document 2 – services_agreement.pdf**", docs) == "**services_agreement**"
    assert _tidy("services_agreement (Document 2) says", docs) == "services_agreement says"
    assert _tidy("Document 1: notice", docs) == "health: notice"
    assert _normalise("a 15‑day period and 50 % credit") == "a 15-day period and 50% credit"


def _fake_client(create):
    from types import SimpleNamespace
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _reply(text, finish="stop"):
    from types import SimpleNamespace
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)])


def test_short_rate_limit_waits_for_the_preferred_model(monkeypatch):
    import time
    import httpx
    from groq import RateLimitError
    import backend.answer_engine as ae

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    limited = RateLimitError("rate limited", body=None,
                             response=httpx.Response(429, headers={"retry-after": "3"}, request=request))
    calls, slept = [], []

    def create(model, **_):
        calls.append(model)
        if len(calls) == 1:
            raise limited
        return _reply("ok [1, p. 2]")

    monkeypatch.setattr(ae, "_client", _fake_client(create))
    monkeypatch.setattr(time, "sleep", slept.append)
    assert ae._chat("prompt", max_tokens=10, temperature=0) == ("ok [1, p. 2]", ae.MODELS[0])
    assert calls == [ae.MODELS[0], ae.MODELS[0]] and slept == [3.5]  # retry-after + margin


def test_truncated_answer_is_trimmed_and_marked(monkeypatch):
    import backend.answer_engine as ae
    text = "Line one is complete [1, p. 2].\nLine two is complete [1, p. 3].\n| table row that was cut"
    monkeypatch.setattr(ae, "_client", _fake_client(lambda model, **_: _reply(text, "length")))
    out, _ = ae._chat("prompt", max_tokens=10, temperature=0)
    assert "cut" not in out.split("\n\n")[0]
    assert out.endswith(ae.SHORTENED_NOTE)
