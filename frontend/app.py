"""
app.py
------
Streamlit UI for Citewise.

A thin client over the FastAPI backend:
  - Sidebar : document library (upload several PDFs, choose which ones a
              question searches, remove your own), backend status, notes
  - Main    : question/answer thread (POST /query)
  - Answers : grounded answer with [document, page] citations, a
              retrieval-match meter (threshold marked), cited documents
              and the source passages grouped by document

Each browser session gets a private workspace id, kept in the URL (?ws=…)
so a refresh keeps your library. Sample documents are shared by everyone.

Visual styling lives in frontend/style.css; theme colours in
.streamlit/config.toml.

Run (from the project root, with the API already running on :8000):
    streamlit run frontend/app.py
"""

import html
import os
import uuid
from pathlib import Path

import requests
import streamlit as st

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DEFAULT_API_URL = os.getenv("CITEWISE_API_URL", "http://127.0.0.1:8000")
# Hosted demos lock the API address: an editable URL would let any visitor make
# the server send requests to an address of their choosing.
API_URL_LOCKED = os.getenv("CITEWISE_LOCK_API_URL", "").lower() in ("1", "true", "yes")
# Evidence threshold (%) shown in the UI; replaced by the backend's value.
THRESHOLD_PCT = 45
REQUEST_TIMEOUT = 180  # seconds — embedding a long PDF can take a while

FRONTEND_DIR = Path(__file__).resolve().parent
FAVICON = FRONTEND_DIR / "assets" / "favicon.png"

# Suggestions for the bundled sample library (health policy, travel policy,
# services agreement)...
SAMPLE_QUESTIONS = [
    "How do I make a claim under each policy, and by when?",
    "What is the grace period for premium payment?",
    "What service credits apply if uptime drops below 99%?",
    "Compare the cancellation and refund terms across the documents",
]
# ...and general ones that work for any uploaded documents.
GENERAL_QUESTIONS = [
    "What does each document cover?",
    "What are the costs or amounts mentioned?",
    "What are the key dates, deadlines or notice periods?",
    "Summarise the obligations of each party",
]

st.set_page_config(
    page_title="Citewise · Ask your documents",
    page_icon=str(FAVICON) if FAVICON.exists() else None,
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"<style>{(FRONTEND_DIR / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
defaults = {
    "messages": [],       # list of {role, content|result}
    "api_url": DEFAULT_API_URL,
    "pending": None,      # question queued by a suggestion button
    "uploader_key": 0,    # bumped to clear the file uploader
    "excluded": set(),    # document ids the user unticked
    "flash": None,        # one-off message after an upload
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

# Private workspace per browser session, kept in the URL across refreshes.
if "ws" not in st.query_params:
    st.query_params["ws"] = uuid.uuid4().hex[:16]
WORKSPACE = st.query_params["ws"]


# ──────────────────────────────────────────────
# API HELPERS
# ──────────────────────────────────────────────
def api_url() -> str:
    return st.session_state.api_url.rstrip("/")


def _call(method: str, path: str, **kwargs) -> dict:
    """HTTP call to the API. Returns {ok, data|detail}."""
    try:
        r = requests.request(method, f"{api_url()}{path}",
                             headers={"X-Workspace": WORKSPACE},
                             timeout=kwargs.pop("timeout", REQUEST_TIMEOUT), **kwargs)
    except requests.RequestException as e:
        return {"ok": False, "detail": f"Could not reach the API: {e}"}
    if r.status_code == 200:
        return {"ok": True, "data": r.json()}
    return {"ok": False, "detail": _extract_detail(r)}


def _extract_detail(response) -> str:
    """Pull FastAPI's {"detail": ...} out of an error response."""
    try:
        body = response.json()
        detail = body.get("detail", body)
        if isinstance(detail, list):  # 422 validation errors
            return "; ".join(d.get("msg", str(d)) for d in detail)
        return str(detail)
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:200]}"


def check_health():
    res = _call("GET", "/health", timeout=5)
    return res["data"] if res["ok"] else None


def list_documents() -> list:
    res = _call("GET", "/documents", timeout=10)
    return res["data"] if res["ok"] else []


def upload_pdf(file) -> dict:
    return _call("POST", "/documents",
                 files={"file": (file.name, file.getvalue(), "application/pdf")})


def delete_document(doc_id: str) -> dict:
    return _call("DELETE", f"/documents/{doc_id}", timeout=30)


def ask_question(question: str, doc_ids: list) -> dict:
    return _call("POST", "/query", json={"question": question, "document_ids": doc_ids})


def stem(filename: str) -> str:
    return os.path.splitext(filename)[0]


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ──────────────────────────────────────────────
# RENDERING
# ──────────────────────────────────────────────
def _match_tier(pct: int) -> tuple:
    """(label, css class) describing how strong the best retrieval match is."""
    if pct >= 70:
        return "strong", "tier-strong"
    if pct >= 58:
        return "moderate", "tier-moderate"
    if pct >= THRESHOLD_PCT:
        return "weak", "tier-weak"
    return "below threshold", "tier-none"


def _meter_html(pct: int, note: str = "") -> str:
    """Thin match meter with the evidence threshold marked on the track."""
    pct = min(max(pct, 0), 100)
    label, cls = _match_tier(pct)
    return f"""
    <div class="meter {cls}">
      <div class="meter-head">
        <span class="eyebrow">Retrieval match</span>
        <span class="mono">{pct}% &middot; {label}</span>
      </div>
      <div class="track">
        <div class="fill" style="width:{pct}%"></div>
        <div class="tick" style="left:{THRESHOLD_PCT}%" title="Evidence threshold"></div>
      </div>
      <div class="meter-foot mono">threshold {THRESHOLD_PCT}%{html.escape(note)}</div>
    </div>"""


def render_question(text: str, scope: str = ""):
    st.html(f'<div class="q"><div class="eyebrow">Question{html.escape(scope)}</div>'
            f'<div class="q-text">{html.escape(text)}</div></div>')


def render_answer(result: dict):
    """Render a /query result: answer, match meter, cited documents, sources."""
    found = result.get("found", False)
    confidence = int(result.get("confidence_pct", 0))
    sources = result.get("sources", []) or []
    error = result.get("error")

    if error:
        st.html(f"""
        <div class="notice notice-error">
          <div class="notice-title">Something went wrong</div>
          <div class="notice-body mono">{html.escape(str(error))}</div>
        </div>""")
        return

    if not found:
        if confidence < THRESHOLD_PCT:
            why = (f"The closest passage matched at {confidence}%, below the "
                   f"{THRESHOLD_PCT}% evidence threshold, so no answer was generated.")
        else:
            why = ("Related sections were found, but none of them actually "
                   "answer the question, so Citewise declined rather than guess.")
        st.html(f"""
        <div class="notice notice-refusal">
          <div class="notice-title">Not stated in the selected documents</div>
          <div class="notice-body">{why}</div>
        </div>""")
        st.html(_meter_html(confidence))
        return

    st.html('<div class="eyebrow answer-label">Answer</div>')
    st.markdown(result.get("answer", ""))

    # Cited pages, grouped by document
    by_doc: dict = {}
    for s in sources:
        by_doc.setdefault(s["source"], []).append(s)
    rows = []
    for name, items in by_doc.items():
        pages = sorted({s["page"] for s in items})
        chips = "".join(f'<span class="chip">p.&nbsp;{p}</span>' for p in pages)
        rows.append(f'<div class="cite-row"><span class="cite-doc">{html.escape(stem(name))}</span>'
                    f'<span class="chips">{chips}</span></div>')
    note = ""
    if result.get("model"):
        note = f" · {result['model'].split('/')[-1]}"
    if result.get("cached"):
        note += " · cached"
    fixed = result.get("citations_corrected", 0)
    if fixed:
        note += f" · {plural(fixed, 'page reference')} corrected"
    st.html(f"""
    <div class="answer-meta">
      {_meter_html(confidence, note)}
      <div class="pages">
        <div class="eyebrow">Cited</div>
        {''.join(rows)}
      </div>
    </div>""")

    if sources:
        label = f"Source passages  ·  {len(sources)}"
        if len(by_doc) > 1:
            label += f"  ·  {len(by_doc)} documents"
        with st.expander(label):
            blocks = []
            for name, items in by_doc.items():
                blocks.append(f'<div class="src-doc mono">{html.escape(name)}</div>')
                for s in items:
                    blocks.append(f"""
                    <div class="src">
                      <div class="src-head mono">
                        <span>p. {s['page']}</span>
                        <span class="muted">{s['relevance_pct']}% match</span>
                      </div>
                      <blockquote>{html.escape(s['excerpt'])}</blockquote>
                    </div>""")
            st.html("".join(blocks))


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.html('<div class="brand"><span class="mark">C</span>'
            '<span class="brand-name">Citewise</span></div>')

    health = check_health()
    healthy = health is not None
    if healthy:
        THRESHOLD_PCT = round(health["confidence_threshold"] * 100)
    status_cls = "online" if healthy else "offline"
    status_txt = "Backend online" if healthy else "Backend unreachable"
    st.html(f'<div class="status {status_cls}"><span class="dot"></span>{status_txt}'
            + ("" if API_URL_LOCKED else
               f'<span class="mono muted">{html.escape(api_url().split("//")[-1])}</span>')
            + '</div>')
    if not healthy:
        st.caption("Start the API from the project root:")
        st.code("python -m uvicorn backend.main:app --port 8000", language="bash")

    documents = list_documents() if healthy else []
    st.html(f'<div class="side-section eyebrow">Library &middot; {len(documents)}</div>')

    if healthy and health.get("indexing_samples"):
        st.html('<div class="hint">Indexing the sample documents (first start only)…</div>')
        if st.button("Refresh", use_container_width=True):
            st.rerun()

    if st.session_state.flash:
        st.html(f'<div class="hint ok">{html.escape(st.session_state.flash)}</div>')
        st.session_state.flash = None

    st.session_state.excluded &= {d["id"] for d in documents}
    for d in documents:
        left, right = st.columns([0.86, 0.14], vertical_alignment="center")
        with left:
            checked = st.checkbox(
                stem(d["filename"]),
                value=d["id"] not in st.session_state.excluded,
                key=f"use_{d['id']}",
                help=f"{d['filename']} · {d['pages']} pages · {d['chunks']} passages"
                     + (" · shared sample" if d["sample"] else ""),
            )
            if checked:
                st.session_state.excluded.discard(d["id"])
            else:
                st.session_state.excluded.add(d["id"])
            meta = f"{d['pages']} pp · {'sample' if d['sample'] else 'yours'}"
            st.html(f'<div class="doc-meta mono">{meta}</div>')
        with right:
            if not d["sample"] and st.button("×", key=f"del_{d['id']}", help="Remove from library"):
                res = delete_document(d["id"])
                if not res["ok"]:
                    st.error(res["detail"])
                st.rerun()

    uploads = st.file_uploader(
        "Add PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        disabled=not healthy,
        label_visibility="collapsed",
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploads:
        if st.button(f"Add {plural(len(uploads), 'document')} to library",
                     type="primary", use_container_width=True):
            added, errors = 0, []
            progress = st.progress(0.0)
            for i, f in enumerate(uploads):
                progress.progress(i / len(uploads), text=f"Reading and embedding {f.name}…")
                res = upload_pdf(f)
                if res["ok"]:
                    added += 1
                else:
                    errors.append(f"{f.name}: {res['detail']}")
            progress.empty()
            for e in errors:
                st.error(e)
            if added:
                st.session_state.flash = f"Added {plural(added, 'document')}."
                st.session_state.uploader_key += 1
                st.rerun()

    st.html(f"""
    <div class="side-section eyebrow">How answers work</div>
    <ol class="how">
      <li>Your question is matched against every passage of the ticked documents.</li>
      <li>If nothing clears the <b>{THRESHOLD_PCT}%</b> evidence threshold, Citewise stops and says so.</li>
      <li>Otherwise the model answers <i>only</i> from those passages and cites the document and page of each fact.</li>
    </ol>""")

    st.html('<div class="side-section"></div>')
    with st.expander("Settings"):
        if not API_URL_LOCKED:
            new_url = st.text_input("API base URL", value=st.session_state.api_url)
            if new_url != st.session_state.api_url:
                st.session_state.api_url = new_url
                st.rerun()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
st.html("""
<div class="masthead">
  <div class="eyebrow">Multi-document Q&amp;A &middot; grounded &middot; cited</div>
  <h1>Ask your documents.<br><em>Check every answer.</em></h1>
  <p>Add policies, contracts, quotations or reports, then ask across all of
  them or just one. Every answer cites the document and page it came from,
  and when the documents don't say, Citewise says so instead of guessing.</p>
</div>
""")

in_scope = [d for d in documents if d["id"] not in st.session_state.excluded]
scope_ids = [d["id"] for d in in_scope]

prompt = st.chat_input(
    "Ask about cover, costs, dates, terms, differences…" if in_scope
    else "Tick at least one document in the library to ask a question",
    disabled=not in_scope,
    max_chars=500,  # the API's limit
)
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

# Empty state: scope line + suggested questions
if not st.session_state.messages and not prompt:
    if documents:
        names = ", ".join(stem(d["filename"]) for d in in_scope[:4])
        more = f" and {len(in_scope) - 4} more" if len(in_scope) > 4 else ""
        st.html(f'<div class="scope mono">Searching {len(in_scope)} of '
                f'{plural(len(documents), "document")}: {html.escape(names)}{more}</div>')
    only_samples = all(d["sample"] for d in in_scope)
    if only_samples:
        suggestions = SAMPLE_QUESTIONS
    elif len(in_scope) == 1:
        suggestions = [q.replace("each document", "this document").replace(" of each party", "")
                       for q in GENERAL_QUESTIONS]
    else:
        suggestions = GENERAL_QUESTIONS
    st.html('<div class="eyebrow suggest-label">Try asking</div>')
    cols = st.columns(2)
    for i, q in enumerate(suggestions):
        if cols[i % 2].button(q, key=f"suggest_{i}", use_container_width=True,
                              disabled=not in_scope):
            st.session_state.pending = q
            st.rerun()

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            render_question(msg["content"], msg.get("scope", ""))
        else:
            render_answer(msg["result"])

if prompt and scope_ids:
    scope = f" · {plural(len(scope_ids), 'document')}"
    st.session_state.messages.append({"role": "user", "content": prompt, "scope": scope})
    with st.chat_message("user"):
        render_question(prompt, scope)

    with st.chat_message("assistant"):
        with st.spinner(f"Searching {plural(len(scope_ids), 'document')}…"):
            res = ask_question(prompt, scope_ids)
        result = res["data"] if res["ok"] else {
            "answer": "", "found": False, "confidence_pct": 0,
            "sources": [], "error": res["detail"],
        }
        render_answer(result)
        st.session_state.messages.append({"role": "assistant", "result": result})
