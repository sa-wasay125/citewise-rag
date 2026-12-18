"""
answer_engine.py
----------------
Answer-generation stage of the Citewise RAG pipeline, with a two-layer
hallucination gate:

  Layer 1 — retrieval gate: if no passage scores at or above
            CONFIDENCE_THRESHOLD for the user's own question, the LLM is
            never called and a fixed "not found" answer is returned.
  Layer 2 — LLM self-check: the prompt allows answers only from the
            supplied excerpts and requires an exact refusal sentence when
            they contain nothing relevant; that refusal is detected and the
            answer is marked found=False with no sources attached.

Between the two gates, broad questions are handled by query expansion:
the LLM rewrites the question into a few document-style search queries,
and the passages they find are merged into the context. The rewrites only
steer the search; the answer is still written solely from document text.

The LLM is served by Groq: GROQ_MODEL first, then GROQ_FALLBACK_MODELS
when it is rate-limited. Identical questions over unchanged documents are
answered from an in-memory cache.
"""

import math
import os
import re
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Set, Tuple
import time
from groq import Groq, RateLimitError
# file_handler loads backend/.env (cwd-independent) and exposes key + model
from collections import OrderedDict
from backend.utils.file_handler import (
    GROQ_API_KEY, GROQ_MODEL, GROQ_FALLBACK_MODELS, EXPAND_BELOW, ANSWER_CACHE_SIZE,
)
from backend.store import get_library
from backend.retriever import retrieve, expand_context, format_sources

# Without a key the API still starts (upload, search and Gate 1 work); only
# LLM steps report an error.
# max_retries=0: the SDK would otherwise wait out rate limits itself (up to a
# minute), which _chat avoids by switching to the next model instead.
_client = Groq(api_key=GROQ_API_KEY, max_retries=0, timeout=60) if GROQ_API_KEY else None
MODELS = [GROQ_MODEL] + [m for m in GROQ_FALLBACK_MODELS if m != GROQ_MODEL]

NOT_FOUND = "This information was not found in the selected documents."

EXPANSION_PROMPT = """You help search inside documents such as insurance policies, contracts, quotations and reports.

Rewrite the user's question as {n} short search queries that use the wording such a document would use: section headings, defined terms and typical clause language. Cover different angles of the question. Do not answer it.

Return only the queries, one per line, with no numbering or extra text.

Question: {question}"""

TRANSLATE_PROMPT = """Translate this question into English for searching English documents. Keep numbers, names and defined terms. Return only the translation.

Question: {question}"""

ANSWER_PROMPT = """You are Citewise. You answer questions using ONLY the document excerpts below. The excerpts may come from one or several documents; each is labelled with its document number and page.

RULES
1. Use only facts stated in the excerpts. Never add anything from your own knowledge, and never guess.
2. If the excerpts contain information relevant to the question, answer with it, even if it only partly answers the question.
3. For broad questions (for example "what is covered?" or "summarise the exclusions"), give a well-organised overview of everything relevant, grouped under short headings or bullet points. If the excerpts may not show the complete picture, say so in one short sentence at the end.
4. When the excerpts come from more than one document, keep the documents apart: say which document each fact comes from, and when the question compares documents, compare them directly (a short table is fine). Never merge facts from different documents into one claim. In prose and headings, refer to a document by its file name (without ".pdf"), never as "Document 1". Unless the question asks about each or all of the documents, leave out a document whose excerpts don't answer the question rather than saying it doesn't specify.
5. Only if the excerpts contain nothing relevant to the question, reply with exactly this sentence and nothing else: "{not_found}"
6. Cite every fact with its document number and page in square brackets, like [1, p. 6] or [2, p. 3], placed directly after the fact it supports. Never collect citations in a separate references list. When several consecutive points come from the same page, cite once at the end of that group instead of on every line.
7. Be concise and precise. Quote exact figures, limits and periods as written, and when the question asks how or by when, include every deadline and time limit the excerpts state: for notifying or giving notice (also called intimation), for filing or submitting, and any outer limit. When a figure depends on a band or tier (for example an availability range or an age band), give every band the question covers, not just the nearest one.
8. Answer in the language of the question, keeping figures, defined terms and citations exactly as in the excerpts.

EXCERPTS
{context}

QUESTION
{question}

ANSWER"""

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# "[1, p. 6]", "[2, pp. 3-4]", "[1, p. 6; 2, p. 3]", "[Document 1, Page 6]"
_CITATION = re.compile(r"\[([^\[\]]*?\d[^\[\]]*?)\]")
_CITE_PART = re.compile(
    r"(?:doc(?:ument)?\s*)?(\d+)\s*[,|:]?\s*(?:p{1,2}\.?|pages?)\s*([\d\s,–\-and&]+)", re.IGNORECASE
)
# Fallback for single-document answers: "(Page 6)", "pages 6 and 8"
_PAGE_REF = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-|–)\s*\d+)*)", re.IGNORECASE)


def _retry_after(error: Exception) -> float:
    """Seconds to wait before retrying a rate-limited call."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after")) + 0.5
    except (TypeError, ValueError):
        m = re.search(r"try again in ([\d.]+)s", str(error))
        return float(m.group(1)) + 0.5 if m else 10.0


class LLMUnavailable(RuntimeError):
    """Every configured model is rate-limited or failing."""


def _normalise(text: str) -> str:
    """Strip reasoning blocks and unify citation brackets across models."""
    text = _THINK_BLOCK.sub("", text)
    text = text.replace("\u3010", "[").replace("\u3011", "]")      # 【 】 (gpt-oss style)
    text = text.replace("\u202f", " ").replace("\u00a0", " ")      # narrow / no-break spaces
    text = re.sub("[\u2010\u2011]", "-", text)                      # "15‑day" -> "15-day"
    text = re.sub(r"(?<=\d) %", "%", text)                          # "50 %" -> "50%"
    return text.strip()


SHORT_WAIT = 8  # seconds worth waiting for the preferred model
SHORTENED_NOTE = "*(Answer shortened. Ask about one document or topic for the full detail.)*"


def _trim_truncated(text: str) -> str:
    """Cut a reply that hit max_tokens back to its last complete line."""
    cut = text.rfind("\n")
    if cut > len(text) // 2:
        text = text[:cut].rstrip()
    return f"{text}\n\n{SHORTENED_NOTE}"


def _chat(prompt: str, max_tokens: int, temperature: float) -> Tuple[str, str]:
    """
    One chat completion. Returns (text, model id).

    Tries MODELS in order. A rate-limited model is waited for only if its
    limit clears within SHORT_WAIT seconds (keeping the strongest model);
    otherwise the next model is tried straight away, since each has its own
    free-tier limits. Only if every model is rate-limited does it wait once
    more, for a per-minute limit of up to 20 s.

    A reply cut off by max_tokens is trimmed to its last complete line and
    marked as shortened, so an answer never ends mid-sentence.
    """
    if _client is None:
        raise LLMUnavailable("GROQ_API_KEY is not set. Add it to backend/.env (or the app's secrets).")
    last_error = None
    shortest_wait = None
    for round_ in range(2):
        for model in MODELS:
            extra = {"include_reasoning": False, "reasoning_effort": "low"} if "gpt-oss" in model else {}
            for attempt in range(2):
                try:
                    response = _client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **extra,
                    )
                    choice = response.choices[0]
                    text = _normalise(choice.message.content or "")
                    if text and getattr(choice, "finish_reason", None) == "length":
                        text = _trim_truncated(text)
                    if text:
                        return text, model
                    break  # empty reply: next model
                except RateLimitError as e:
                    last_error = e
                    wait = _retry_after(e)
                    if attempt == 0 and wait <= SHORT_WAIT:
                        print(f"[!] {model} rate limited for {wait:.0f}s, waiting")
                        time.sleep(wait)
                        continue
                    shortest_wait = wait if shortest_wait is None else min(shortest_wait, wait)
                    print(f"[!] {model} rate limited ({wait:.0f}s), trying the next model")
                    break
                except Exception as e:  # model retired, network error...
                    last_error = e
                    print(f"[!] {model} unavailable ({type(e).__name__}), trying the next model")
                    break
        # Every model failed this round. Wait once for a short per-minute limit.
        if round_ == 0 and shortest_wait is not None and shortest_wait <= 20:
            time.sleep(shortest_wait)
            continue
        break
    if isinstance(last_error, RateLimitError):
        raise LLMUnavailable(
            "The language models are busy (free-tier rate limit). Please try again in a minute.")
    raise LLMUnavailable(f"The language model call failed: {last_error}")


_ENGLISH_FUNCTION_WORDS = {
    "the", "is", "are", "was", "what", "which", "who", "how", "when", "where", "why",
    "of", "for", "to", "in", "on", "and", "or", "does", "do", "can", "my", "this",
    "that", "it", "be", "with", "under", "a", "an", "if", "any", "there", "i",
}


def _looks_non_english(question: str) -> bool:
    """A question of 3+ words with no common English function word."""
    words = re.findall(r"[^\W\d_]+", question.lower())
    return len(words) >= 3 and not (set(words) & _ENGLISH_FUNCTION_WORDS)


def _translate(question: str) -> str:
    """English rendering of a non-English question, or "" if that fails."""
    try:
        text, _ = _chat(TRANSLATE_PROMPT.format(question=question), max_tokens=120, temperature=0)
        return text.strip().strip('"').splitlines()[0].strip()
    except Exception as e:
        print(f"[!] Translation skipped: {e}")
        return ""


def _expand_query(question: str, n: int = 4) -> List[str]:
    """
    Ask the LLM for `n` document-style rephrasings of `question`.

    Used only to find more relevant passages. Failures are non-fatal: the
    answer then uses the passages found for the original question alone.
    """
    try:
        raw, _ = _chat(EXPANSION_PROMPT.format(n=n, question=question),
                       max_tokens=150, temperature=0.2)
    except Exception as e:
        print(f"[!] Query expansion skipped: {e}")
        return []

    queries = []
    for line in raw.splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if q and q.lower() != question.lower():
            queries.append(q)
    return queries[:n]


def _page_numbers(text: str) -> List[int]:
    """'6', '6, 8', '3-5', '6 and 8' -> page numbers (ranges expanded)."""
    pages = []
    for a, b in re.findall(r"(\d+)(?:\s*[–-]\s*(\d+))?", text):
        lo, hi = int(a), int(b) if b else int(a)
        pages.extend(range(lo, min(hi, lo + 20) + 1))
    return pages


def _parse_citation(inner: str) -> List[Tuple[int, int]]:
    """'1, p. 6; 2, pp. 3-4' -> [(1, 6), (2, 3), (2, 4)]."""
    pairs = []
    for label, pages in _CITE_PART.findall(inner):
        pairs.extend((int(label), p) for p in _page_numbers(pages))
    return pairs


def _cited(answer: str, single_document: bool = False) -> Set[Tuple[int, int]]:
    """(document label, page) pairs the answer cites."""
    pairs: Set[Tuple[int, int]] = set()
    for inner in _CITATION.findall(answer):
        pairs.update(_parse_citation(inner))
    if not pairs and single_document:
        for group in _PAGE_REF.findall(answer):
            pairs.update((1, p) for p in _page_numbers(group))
    return pairs


def _cited_pages(answer: str) -> List[int]:
    """Page numbers the answer cites, in any citation style."""
    return sorted({p for _, p in _cited(answer, single_document=True)})


_BARE_PAGES = re.compile(r"^\s*(?:p{1,2}\.?|pages?)\s*([\d\s,–\-and&]+)$", re.IGNORECASE)


def _readable_citations(answer: str, documents: List[Dict[str, Any]],
                        name_documents: bool = None) -> str:
    """
    Rewrite [1, p. 6] as [travel_insurance_policy, p. 6] for display.

    Citations name the document unless only one document was searched
    (`name_documents` False). A bare "[p. 6]" the model wrote when all its
    excerpts came from one document gets that document's name too, so a
    reader who searched several documents can always tell which one is meant.
    """
    names = {d["label"]: os.path.splitext(d["filename"])[0] for d in documents}
    if name_documents is None:
        name_documents = len(documents) > 1
    single = not name_documents

    def repl(m):
        pairs = _parse_citation(m.group(1))
        bare = _BARE_PAGES.match(m.group(1))
        if not pairs and bare and len(documents) == 1:
            pairs = [(documents[0]["label"], p) for p in _page_numbers(bare.group(1))]
        if not pairs or any(l not in names for l, _ in pairs):
            return m.group(0)
        by_doc: Dict[int, List[int]] = {}
        for l, p in pairs:
            by_doc.setdefault(l, [])
            if p not in by_doc[l]:
                by_doc[l].append(p)
        parts = []
        for l, pages in by_doc.items():
            pp = "p." if len(pages) == 1 else "pp."
            ref = f"{pp} {', '.join(map(str, pages))}"
            parts.append(ref if single else f"{names[l]}, {ref}")
        return "[" + "; ".join(parts) + "]"

    return _CITATION.sub(repl, answer)


_TOKEN = re.compile(r"[a-z]{4,}|\d[\d,.]*", re.IGNORECASE)
_STOP = {
    "with", "under", "while", "this", "that", "from", "have", "will", "been", "which",
    "their", "such", "also", "only", "each", "other", "more", "than", "into", "upon",
    "shall", "these", "those", "there", "where", "when", "what", "both", "based",
    "provided", "excerpts", "document", "documents", "page",
}


def _tokens(text: str) -> Set[str]:
    """Content words (4+ letters, not stopwords) and numbers ("1,500" == "1500")."""
    out = set()
    for t in _TOKEN.findall(text):
        t = t.lower().rstrip(",.")
        if t[0].isdigit():
            t = t.replace(",", "")
            if len(t) < 2:
                continue
        elif t in _STOP:
            continue
        out.add(t)
    return out


def _rarity_weights(corpus: List[Dict[str, Any]]):
    """Word weight = squared inverse document frequency over `corpus`."""
    doc_freq: Dict[str, int] = {}
    for r in corpus:
        for t in _tokens(r["text"]):
            doc_freq[t] = doc_freq.get(t, 0) + 1
    n = len(corpus)
    return lambda t: math.log((n + 1) / (doc_freq.get(t, 0) + 0.5)) ** 2  # squared: rare terms dominate


def _evidence(passage: Dict[str, Any], claim_tokens: Set[str], weight) -> float:
    return sum(weight(t) for t in _tokens(passage["text"]) & claim_tokens)


def _supporting(passages: List[Dict[str, Any]], answer: str,
                corpus: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Of the passages on the cited pages, keep the ones the answer drew on.

    A page often holds several retrieved passages, and only some of them
    support the answer. Each passage is scored by the words it shares with
    the answer (content words and numbers), each weighted by its rarity
    across the retrieved passages (`corpus`), so specific terms
    ("ambulance", "1,500") count and boilerplate ("policy", "insured")
    barely does. On every cited page the best passage is kept, plus any
    scoring at least 60% as well.
    """
    weight = _rarity_weights(corpus or passages)
    answer_tokens = _tokens(_CITATION.sub(" ", answer))  # citations aren't content
    score = {r["row"]: _evidence(r, answer_tokens, weight) for r in passages}
    best_on_page: Dict[Tuple[int, int], float] = {}
    for r in passages:
        key = (r["label"], r["page_number"])
        best_on_page[key] = max(best_on_page.get(key, 0.0), score[r["row"]])
    return [r for r in passages
            if score[r["row"]] >= 0.6 * best_on_page[(r["label"], r["page_number"])]]


def _best_supported(answer: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Passages whose evidence for the answer is at least half the best one's."""
    weight = _rarity_weights(results)
    tokens = _tokens(_CITATION.sub(" ", answer))
    scored = [(_evidence(r, tokens, weight), r) for r in results]
    best = max((sc for sc, _ in scored), default=0.0)
    if best <= 0:
        return results
    return [r for sc, r in scored if sc >= 0.5 * best]


def _pages_for_figures(figures: Set[str], pairs: List[Tuple[int, int]],
                       results: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """
    (label, page) pairs to add so every figure in a claim is on a cited page.

    A figure counts as "on a page" if a retrieved passage from that page
    contains it. Figures found on no retrieved page, or already on a cited
    page, need nothing. A missing figure is credited to the page holding the
    most of the missing figures (ties: the lowest page), within the documents
    the citation already names.
    """
    labels = {l for l, _ in pairs}
    on_page: Dict[Tuple[int, int], Set[str]] = {}
    for r in results:
        if r["label"] in labels:
            key = (r["label"], r["page_number"])
            on_page.setdefault(key, set()).update(t for t in _tokens(r["text"]) if t[0].isdigit())
    covered = set().union(*(on_page.get(p, set()) for p in pairs))
    missing = {f for f in figures if f not in covered and any(f in v for v in on_page.values())}
    added: List[Tuple[int, int]] = []
    while missing:
        best = max(sorted(on_page), key=lambda k: len(on_page[k] & missing))
        if not on_page[best] & missing:
            break
        added.append(best)
        missing -= on_page[best]
    return added


def _verify_citations(answer: str, results: List[Dict[str, Any]]) -> Tuple[str, int]:
    """
    Check every [doc, page] citation against the claim it follows.

    The claim is the text between the previous citation (or line start) and
    this one. Among the retrieved passages of the cited document, if a
    passage on another page supports the claim at least twice as strongly
    as anything on the cited page, the page number is corrected.

    Only unambiguous citations are checked: the citation must close its
    claim (nothing but punctuation after it on the line, so "[1, p. 3] for
    the deadlines" style references are left alone) and the claim must have
    at least 4 content words.

    Figures get a stricter check: every number in the claim must appear on a
    cited page. If one appears only on another retrieved page of the same
    document (a limit from a schedule table, say, quoted next to a condition
    from the wording), that page is added to the citation.
    Returns (answer, number of corrected citations).
    """
    weight = _rarity_weights(results)
    fixes = 0
    out, last = [], 0
    for m in _CITATION.finditer(answer):
        start = max(answer.rfind("\n", 0, m.start()) + 1, last)
        claim = _tokens(_CITATION.sub(" ", answer[start:m.start()]))
        line_end = answer.find("\n", m.end())
        trailing = answer[m.end(): line_end if line_end != -1 else len(answer)]
        trailing = _CITATION.split(trailing)[0] if _CITATION.search(trailing) else trailing
        closes_claim = len(trailing.strip(" .,;:)*_")) == 0
        figures = {t for t in claim if t[0].isdigit()} if closes_claim else set()
        if len(claim) < 4 or not closes_claim:
            claim = set()  # ambiguous: leave this citation as written
        pairs = _parse_citation(m.group(1))
        new_pairs = []
        for label, page in pairs:
            own = [r for r in results if r["label"] == label]
            if not claim or not own:
                new_pairs.append((label, page))
                continue
            scored = [(_evidence(r, claim, weight), r["page_number"]) for r in own]
            best_score, best_page = max(scored)
            on_page = max((sc for sc, pg in scored if pg == page), default=0.0)
            if best_page != page and best_score > 0 and on_page * 2 <= best_score:
                print(f"[i] Citation corrected: document {label}, p. {page} -> p. {best_page}")
                fixes += 1
                page = best_page
            if (label, page) not in new_pairs:
                new_pairs.append((label, page))
        if figures and new_pairs:
            added = _pages_for_figures(figures, new_pairs, results)
            if added:
                print(f"[i] Citation extended for figures: {added}")
                fixes += 1
                new_pairs = sorted(set(new_pairs) | set(added))
        out.append(answer[last:m.start()])
        if pairs and new_pairs != pairs:
            out.append("[" + "; ".join(f"{l}, p. {pg}" for l, pg in new_pairs) + "]")
        else:
            out.append(m.group(0))
        last = m.end()
    out.append(answer[last:])
    return "".join(out), fixes


def _tidy(answer: str, documents: List[Dict[str, Any]]) -> str:
    """Refer to documents by name: no .pdf extension, no "(Document 2)" labels."""
    names = {}
    for i, d in enumerate(documents, start=1):
        stem = os.path.splitext(d["filename"])[0]
        answer = answer.replace(d["filename"], stem)
        names[d.get("label", i)] = stem
    answer = re.sub(r"\s*\((?:document|doc\.?)\s*\d+\)", "", answer, flags=re.IGNORECASE)
    answer = re.sub(r"\bDocument (\d+)\b",
                    lambda m: names.get(int(m.group(1)), m.group(0)), answer)
    # "Document 2 – name.pdf" became "name – name": keep one
    for stem in set(names.values()):
        e = re.escape(stem)
        answer = re.sub(rf"\b{e}\s*(?:[–—:-]\s*|\(\s*){e}\b\)?", stem, answer)
    # "...date**[p. 3]" -> "...date** [p. 3]"
    return re.sub(r"(?<=\S)\[(?=(?:[^\[\]]*, )?pp?\. \d)", " [", answer)


def _is_not_found_response(answer: str) -> bool:
    """
    Layer-2 gate: detect when the LLM declined to answer.

    Only a genuine refusal counts: the answer starts with the refusal
    sentence, or is a short reply made of a refusal phrase. A long answer
    that mentions in passing that some detail "is not specified" is a real
    (partial) answer and is kept.
    """
    text = answer.strip().strip('"').lower()
    if text.startswith(NOT_FOUND.lower().rstrip(".")):
        return True
    phrases = (
        "not found in the",
        "not mentioned in the",
        "not specified in the",
        "does not contain",
        "do not contain",
        "no information",
        "cannot find",
    )
    return len(text) < 160 and any(p in text for p in phrases)


def _refusal(query: str, confidence_pct: int, reason: str, error: str = None,
             answer: str = NOT_FOUND) -> Dict[str, Any]:
    return {
        "question": query, "answer": answer, "found": False,
        "confidence_pct": confidence_pct, "sources": [], "documents": [],
        "model": None, "error": error, "reason": reason,
    }


_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()


def generate_answer(query: str, doc_ids: List[str]) -> Dict[str, Any]:
    """
    Answer `query` strictly from the documents in `doc_ids`.

    Returns a dict with keys: question, answer, found, confidence_pct
    (best retrieval score for the user's question, as a percentage),
    sources (passages behind the answer, empty when not found), documents
    (the documents the answer cites), model (the LLM that wrote it), cached,
    error (LLM error or None) and reason (why found is False, if it is).
    """
    key = (" ".join(query.lower().split()), tuple(sorted(doc_ids)), get_library().version)
    if key in _cache:
        _cache.move_to_end(key)
        return {**_cache[key], "question": query, "cached": True}

    result = _generate(query, doc_ids)
    if not result.get("error") and ANSWER_CACHE_SIZE > 0:
        _cache[key] = result
        while len(_cache) > ANSWER_CACHE_SIZE:
            _cache.popitem(last=False)
    return {**result, "cached": False}


def _generate(query: str, doc_ids: List[str]) -> Dict[str, Any]:
    # Step 1 — Retrieve for the user's own question
    retrieval = retrieve(query, doc_ids)
    search_query = query

    # The embedding model is English-only: a question in another language
    # that misses Gate 1 is searched again in English (one extra LLM call,
    # spent only on such questions). The answer stays in the user's language.
    if not retrieval["found"] and _looks_non_english(query):
        english = _translate(query)
        if english and english.lower() != query.lower():
            retry = retrieve(english, doc_ids)
            if retry["top_score"] > retrieval["top_score"]:
                retrieval, search_query = retry, english
    confidence_pct = int(retrieval["top_score"] * 100)

    # Step 2 — Gate 1: no answer unless the documents have evidence
    if not retrieval["found"]:
        return _refusal(query, confidence_pct, retrieval.get("reason", ""))

    try:
        # Step 3 — Widen the context with document-style rephrasings, unless
        # the question already matched strongly (saves an LLM call)
        if retrieval["top_score"] < EXPAND_BELOW:
            retrieval = expand_context(retrieval, _expand_query(search_query))

        # Step 4 — Grounded answer
        raw_answer, model = _chat(
            ANSWER_PROMPT.format(
                context=retrieval["context"], question=query, not_found=NOT_FOUND
            ),
            max_tokens=1600,
            temperature=0.1,
        )
    except LLMUnavailable as e:
        return _refusal(query, confidence_pct, "LLM call failed", error=str(e),
                        answer="An error occurred while generating the answer.")

    # Step 5 — Gate 2: did the model decline?
    if _is_not_found_response(raw_answer):
        result = _refusal(query, confidence_pct, "LLM determined answer not in documents")
        result["model"] = model
        return result

    # Step 6 — Sources: the passages on the (document, page) pairs the
    # answer cites that its wording draws on (all passages if it cites none).
    documents = retrieval["documents"]
    raw_answer, corrected = _verify_citations(raw_answer, retrieval["results"])
    cited = _cited(raw_answer, single_document=len(documents) == 1)
    used = [r for r in retrieval["results"] if (r["label"], r["page_number"]) in cited]
    if used:
        used = _supporting(used, raw_answer, retrieval["results"])
    else:  # no parseable citations: keep the passages the answer's wording draws on
        used = _best_supported(raw_answer, retrieval["results"])
    cited_docs = {r["doc_id"] for r in used}

    return {
        "question":       query,
        "answer":         _tidy(_readable_citations(raw_answer, documents,
                                                name_documents=len(doc_ids) > 1), documents),
        "found":          True,
        "confidence_pct": confidence_pct,
        "sources":        format_sources(used),
        "documents":      [{"id": d["id"], "filename": d["filename"]}
                           for d in documents if d["id"] in cited_docs],
        "model":          model,
        "citations_corrected": corrected,
        "error":          None,
        "reason":         None,
    }


if __name__ == "__main__":
    from backend.store import get_library, SAMPLES_WORKSPACE

    ids = [d["id"] for d in get_library().list(SAMPLES_WORKSPACE)]
    for q in ["What is the grace period for premium payment?",
              "How do I make a claim under each policy?",
              "Who is the CEO of Apple?"]:
        r = generate_answer(q, ids)
        print(f"\nQ: {q}\n  found={r['found']} conf={r['confidence_pct']}%\n  {r['answer'][:400]}")
