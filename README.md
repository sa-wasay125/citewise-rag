<p align="center">
  <img src="docs/banner.png" alt="Citewise: ask your documents, check every answer." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-1C232B?style=flat-square&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/FastAPI-0.115-1F5C4A?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.38-1F5C4A?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/vector_store-FAISS-1F5C4A?style=flat-square" alt="FAISS">
  <img src="https://img.shields.io/badge/LLM-Groq-1F5C4A?style=flat-square" alt="Groq">
  <img src="https://img.shields.io/badge/tests-52_passing-1F5C4A?style=flat-square&logo=pytest&logoColor=white" alt="52 tests passing">
  <img src="https://img.shields.io/badge/docker-ready-1F5C4A?style=flat-square&logo=docker&logoColor=white" alt="Docker ready">
  <a href="https://citewise-rag.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit"></a>
</p>

<p align="center">
  <a href="https://citewise-rag.streamlit.app"><b>▶ Try the live demo</b></a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#deploy-for-free">Deploy for free</a> &nbsp;·&nbsp;
  <a href="#api">API</a> &nbsp;·&nbsp;
  <a href="#engineering-decisions">Engineering decisions</a>
</p>

---

Policies, contracts and quotations are long, and the answer to a real question is often spread across several of them. General-purpose chatbots answer confidently from what such documents *usually* say, and you can't tell which parts they made up.

**Citewise answers only from your documents, and shows its working.** Build a library of PDFs, then ask across all of them or just the ones you tick. Every answer comes with:

- **a citation for every fact**, as `[document, page]`, checked against the retrieved text and corrected if the model got the page wrong,
- **the exact source passages**, grouped by document, so you can read the wording yourself,
- **a retrieval-match score** shown against the evidence threshold,
- and **a refusal** when the documents don't contain the answer, instead of a guess.

<br>

<p align="center">
  <img src="docs/screenshots/answer.png" alt="A question answered across two policies, each fact cited by document and page" width="100%">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/sources.png" alt="A comparison across two documents with the supporting passages expanded">
      <p align="center"><sub><b>Compare documents, then check.</b> Two policies compared in one answer. The sources show only the passages the answer actually used.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/refusal.png" alt="An off-topic question being refused">
      <p align="center"><sub><b>It knows when to stop.</b> An off-topic question scores 37%, below the 45% threshold, so no LLM is called.</sub></p>
    </td>
  </tr>
</table>

---

## What it does

| | |
|---|---|
| **A document library** | Upload several PDFs (policies, contracts, quotations, reports, CVs). Three sample documents are built in. Tick which ones a question should search. |
| **Cross-document answers** | *"How do I make a claim under each policy?"* gets one answer per document, kept apart and each fact cited. Comparisons can come back as a table. |
| **Scoped questions** | Name a document (*"in the travel policy…"*) or tick only that one, and nothing else is searched. |
| **Verified citations** | Each `[document, page]` is checked against the passages it claims to come from. A wrong page number is corrected, every figure must appear on a cited page, and the answer says when anything was fixed. |
| **Honest refusals** | Two independent gates stop answers that the documents don't support. |
| **Private by default** | Each browser session gets its own workspace. Uploads are invisible to other visitors, and removing a document deletes the file. |
| **Built for a free tier** | Answer cache, automatic model fallback and selective query expansion keep it running on Groq's free quota. |

---

## How it works

<p align="center">
  <img src="docs/architecture.png" alt="Citewise architecture: ingestion into a shared FAISS library, then a two-gate answering pipeline" width="100%">
</p>

**Ingestion.** Each PDF is extracted page by page, cleaned (including re-joining letter-spaced headings such as `S O F T W A R E`), split into 500-character chunks that keep their page number, embedded locally with `BAAI/bge-base-en-v1.5`, and added to **one FAISS index shared by the whole library**. Every vector row is tagged with its document, so a search can be limited to any subset of documents with an ID selector, without one index per document.

**Answering** a question over the ticked documents:

| Step | What happens | Where |
|---|---|---|
| **Retrieve** | The question is embedded once and searched **per document** (top 5 each), so a 27-page policy can't crowd a 2-page agreement out of the results. | `retriever.py` |
| **Gate 1 · evidence** | If no passage reaches the 45% cosine-similarity threshold, Citewise refuses with **no LLM call**: it costs nothing and can't hallucinate. | `retriever.py` |
| **Select documents** | If the question names documents (*"the travel policy"*), only those are used. Otherwise a document joins the answer only if its best passage is within 10 points of the overall best, so a question about one document isn't padded with loosely related text from the others. | `retriever.py` |
| **Expand** | For weaker matches (< 70%), the LLM rewrites the question into four searches in document vocabulary (*"scope of cover"*, *"benefits payable"*). This finds the sections that answer broad questions. The rewrites only steer the search. | `answer_engine.py` |
| **Answer** | Up to 12 passages, interleaved fairly across documents and labelled `[Document N \| Page P]`, go to the LLM with strict rules: excerpts only, keep documents apart, cite every fact. | `answer_engine.py` |
| **Gate 2 · check** | If the model declines (related text was found, but it doesn't answer the question), the response is marked `found: false` with no sources. | `answer_engine.py` |
| **Verify** | Each citation is checked against the claim it follows, and each figure in the claim against the cited pages. Sources are cut down to the passages whose wording the answer actually uses. | `answer_engine.py` |

---

## Evaluation

End-to-end through the API, on one mixed library of **five documents**: the three bundled samples plus two real documents of the author's (a software quotation and a CV, not included in the repo). Every question searched the whole library unless a scope is given.

| Category | Example | Result |
|---|---|---|
| Single-document facts | *"What is the emergency dental treatment limit?"* → travel policy only | **8 / 8** answered from the right document |
| Broad questions | *"Summarise the services agreement"* | **3 / 3** answered as a cited overview |
| Cross-document | *"Compare how the travel policy and the services agreement can be cancelled"* | **3 / 3** cited exactly the documents involved |
| Scoped search | grace period asked of the travel policy + agreement only (only the health policy has one) | **2 / 2** correct, incl. a correct refusal |
| Off-topic | *"Who is the CEO of Apple?"*, *"What is the price of bitcoin today?"* | **4 / 4** refused |

**20 / 20 as expected**, both with the main model (`qwen3.8-27b`) and in a second run answered entirely by the fallback (`gpt-oss-120b`, after the main model's daily quota ran out). A pass requires the right `found` value *and* the exact set of cited documents. Off-topic questions scored 37–50%; all but one stopped at Gate 1 without an LLM call, and the remaining one was refused by Gate 2. A spot check of every numeric citation in two long answers against the PDFs found no wrong pages.

**Fact check (latest run).** A second suite of 20 questions on the three bundled samples also checks the *content*: each answer must contain the exact figures from the PDFs (e.g. grace period **15 days**, dental limit **USD 500**, uptime **99.9%**, claim deadlines **48 hours** and **30 days**). Result: **20 / 20**, median response **0.9 s**, slowest **3.4 s**; and **20 / 20** again in a rerun answered by the fallback model after the main model's daily quota ran out. A rate-limited model is waited for only if its limit clears within 8 s; otherwise the next model answers at once, which cut the slowest answer from 53 s.

**Live-site audit.** A browser script drives the deployed app end to end: the suggested questions (with fact checks), an off-topic question, a question in Spanish, a long question, uploading a PDF, asking about it and removing it, while watching for error boxes and browser console errors. It found and led to these fixes:

| Found | Fix |
|---|---|
| Long comparisons cut off mid-table at the token limit | Higher limit; a reply that still runs out is trimmed to its last complete line and marked as shortened |
| Citations shown as a bare `[p. 3]` when several documents were searched | Citations always name the document unless only one was searched |
| *"Below 99% uptime"* answered with one band (25%) and not the 50% band below 95% | Prompt: give every band or tier the question covers |
| Questions in other languages refused (English-only embeddings) | Below the threshold, a non-English question is translated for the search only; the answer comes back in the user's language |
| Headings like *"services_agreement – services_agreement"* | Repeated document names collapsed |
| Questions over 500 characters typed, then rejected | The input box stops at 500 characters |
| The API address was editable by any visitor (the server would call any URL) | Locked and hidden on the hosted app (`CITEWISE_LOCK_API_URL`) |

The only console errors left come from Streamlit Cloud's own page wrapper, not the app.

---

## Quick start

**You'll need** Python 3.10 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/sa-wasay125/citewise-rag.git
cd citewise-rag

conda create -n citewise python=3.10 -y
conda activate citewise
pip install -r requirements.txt
```

Create `backend/.env`:

```ini
GROQ_API_KEY=your-groq-api-key
```

Run the API and the UI in two terminals, both from the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run frontend/app.py
```

Open **http://localhost:8501**. The three sample documents are indexed on first start (about a minute). Try a suggested question, or add your own PDFs from the sidebar.

> The embedding model (~440 MB) downloads on first start and runs locally after that. Only query expansion and answer writing call an external API, and they send only the question and the retrieved passages, never whole documents.

---

## Deploy for free

The live demo runs at **[citewise-rag.streamlit.app](https://citewise-rag.streamlit.app)**. Uploads there are temporary: free hosting resets when the app restarts. **Streamlit Community Cloud** hosts it for free, straight from this GitHub repository. `streamlit_app.py` runs the API on a background thread inside the Streamlit process, so the whole app is one service:

1. Fork this repository (or use your own copy).
2. At [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repository and branch `main`, and set the main file to `streamlit_app.py`. Under **Advanced settings**, choose Python 3.10.
3. In the same settings, paste your key into **Secrets**:

```toml
GROQ_API_KEY = "your-groq-api-key"
```

The first start takes a few minutes while it installs CPU-only PyTorch and downloads the embedding model. After that, every push to `main` redeploys automatically. Free apps sleep after a stretch with no visitors, so a scheduled GitHub Action (`.github/workflows/keep-awake.yml`) opens the demo in a headless browser every hour to keep it awake and warm. Run the same single-process app locally with `streamlit run streamlit_app.py`.

**Docker.** The `Dockerfile` runs the API and UI as two processes in one container, with the embedding model built into the image:

```bash
docker build -t citewise .
docker run -p 7860:7860 -e GROQ_API_KEY=your-key citewise
```

**Staying inside the free quota.** Groq's free tier allows about 100 requests per day per model, so Citewise:
- answers repeated questions on unchanged documents from a cache (visitors tend to click the same suggestions),
- skips query expansion when the question already matches strongly,
- falls back to the next model in `GROQ_FALLBACK_MODELS` when one model's quota runs out,
- shows which model wrote each answer.

---

## API

Interactive docs are served at **http://127.0.0.1:8000/docs**. Send an `X-Workspace` header to keep a private library; without it you share the `default` workspace.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Status, threshold, models, library size |
| `GET` | `/documents` | Your documents and the shared samples |
| `POST` | `/documents` | Add a PDF (multipart `file`). The same name replaces the old copy. |
| `DELETE` | `/documents/{id}` | Remove one of your documents and its file |
| `POST` | `/query` | `{"question": "...", "document_ids": [...]}`. Omit `document_ids` to search everything. |

```bash
curl -X POST http://127.0.0.1:8000/documents -H "X-Workspace: me" -F "file=@contract.pdf"

curl -X POST http://127.0.0.1:8000/query -H "X-Workspace: me" \
     -H "Content-Type: application/json" \
     -d '{"question": "How do I make a claim under each policy, and by when?"}'
```

<details>
<summary><b>Example response</b></summary>

```json
{
  "question": "Which of the two insurance policies covers ambulance or evacuation costs, and up to what amount?",
  "answer": "- **travel_insurance_policy**: emergency medical evacuation and repatriation up to **USD 250,000** per insured person [travel_insurance_policy, p. 1].\n- **health_insurance_policy**: ambulance expenses up to **INR 1,500** (1% of the Sum Insured per policy period) [health_insurance_policy, p. 7].",
  "found": true,
  "confidence_pct": 60,
  "sources": [
    {
      "document_id": "b807137202",
      "source": "travel_insurance_policy.pdf",
      "page": 1,
      "relevance_pct": 69,
      "excerpt": "3. Schedule of benefits … Emergency medical evacuation and repatriation USD 250,000 …"
    },
    {
      "document_id": "d8be55b219",
      "source": "health_insurance_policy.pdf",
      "page": 7,
      "relevance_pct": 67,
      "excerpt": "… 8. Ambulance Expenses: 1% of Sum Insured per Policy period up to a maximum of INR 1500 …"
    }
  ],
  "documents": [
    {"id": "b807137202", "filename": "travel_insurance_policy.pdf"},
    {"id": "d8be55b219", "filename": "health_insurance_policy.pdf"}
  ],
  "model": "qwen/qwen3.8-27b",
  "cached": false,
  "citations_corrected": 0,
  "error": null
}
```

For a refused question, `found` is `false`, `answer` is *"This information was not found in the selected documents."* and `sources` is empty.
</details>

<details>
<summary><b>Validation rules</b></summary>

| Case | Status |
|---|---|
| Non-PDF, empty or oversized upload (> `MAX_UPLOAD_MB`) | `400` |
| Library full (`MAX_DOCS_PER_WORKSPACE`) | `400` |
| PDF with no extractable text (scanned / image-only) | `422` |
| Empty, whitespace-only or > 500-character question | `400` |
| Unknown `document_ids`, or deleting someone else's document | `404` |
| Deleting a sample document | `403` |
| Malformed `X-Workspace` header | `400` |
</details>

<details>
<summary><b>All configuration options</b></summary>

Set in `backend/.env` (or as environment variables / Space secrets). Relative paths resolve against the project root.

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | (required for answers) | Without it the app still starts, indexes and refuses off-topic questions; answers report an error. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Main answering model. |
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-120b,openai/gpt-oss-20b` | Tried in order when the main model is rate-limited. |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum cosine similarity for a passage to count as evidence (Gate 1). Calibrated for the default embedding model. |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Any sentence-transformers model. Re-calibrate the threshold if you change it. |
| `TOP_K` | `5` | Passages retrieved per document per search. |
| `MAX_CONTEXT_CHUNKS` | `12` | Passages sent to the LLM. |
| `DOC_MARGIN` | `0.10` | How close to the best match a document must be to join an answer. |
| `EXPAND_BELOW` | `0.70` | Query expansion runs only when the best match is below this. |
| `ANSWER_CACHE_SIZE` | `256` | Cached answers (0 disables). |
| `MAX_UPLOAD_MB` / `MAX_DOCS_PER_WORKSPACE` | `20` / `10` | Limits that protect a public deployment. |
| `SEED_SAMPLES` | `true` | Index `docs/samples/*.pdf` on startup. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking, in characters. |
| `UPLOAD_DIR` / `FAISS_INDEX_DIR` | `data/uploads` / `data/faiss_index` | Storage locations. |
| `CITEWISE_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the UI. |
</details>

---

## Testing

```bash
pytest -v
```

52 tests, run against a **temporary library** (see `tests/conftest.py`), so they never touch your own documents.

| Area | Covered |
|---|---|
| Library | upload, list, replace by name, delete (file removed from disk), shared read-only samples, workspace isolation, index rebuild after removal |
| Upload validation | non-PDF, empty, oversized and text-less PDFs; malformed workspace ids |
| Query validation | empty, whitespace, too long, missing field, unknown document ids |
| Hallucination gate | an off-topic question is refused with no sources |
| Multi-document | the right document is cited; scope limits the search; a cross-document question cites both policies |
| Citations | parsing every citation style, readable rewriting, wrong-page correction, figure-to-page checks, supporting-passage selection |
| Robustness | answer cache, model-output normalisation, named-document detection, store persistence |

Tests that depend on the LLM are skipped, not failed, if Groq is unreachable, so the retrieval pipeline is always verified.

---

## Project structure

```
├── backend/
│   ├── main.py              FastAPI app: library + query endpoints, workspaces, sample seeding
│   ├── store.py             Document library: one FAISS index, per-document search, add/remove
│   ├── rag_pipeline.py      PDF → clean text → chunks with page metadata
│   ├── embedder.py          Local BGE embeddings, document ingestion
│   ├── retriever.py         Per-document retrieval, Gate 1, document selection, context
│   ├── answer_engine.py     Expansion, grounded prompt, Gate 2, citation checks, cache, fallback
│   └── utils/file_handler.py   Single config authority (.env, paths, limits)
├── frontend/
│   ├── app.py               Streamlit UI: library sidebar, scoped Q&A
│   └── style.css            UI styling
├── docs/samples/            Three sample PDFs (two are fictional specimens)
├── deploy/start.sh          Container start script (API + UI)
├── streamlit_app.py         One-process entry point for Streamlit Community Cloud
├── Dockerfile               API + UI in one image
└── tests/                   Integration + unit tests
```

---

## Engineering decisions

**One index, filtered search.** A FAISS index per document would need many indexes loaded and merged scores. Instead every vector row is tagged with its document and searched through an `IDSelectorBatch`. The index stays exact (`IndexFlatIP` over normalised vectors, so scores are true cosine similarities), and removing a document rebuilds it from the stored vectors in milliseconds, with nothing re-embedded.

**Fairness across documents.** Retrieving the global top-K let the 261-chunk health policy fill every slot. Retrieval is now per document, and the context is interleaved round-robin, so comparisons see both sides.

**An embedding model chosen by measurement.** The first version used `all-MiniLM-L6-v2`. On a real quotation it scored the in-scope *"what is covered"* at 19%, *lower* than the off-topic *"Who is the CEO of Apple?"* scored on the sample policy (24%), so no threshold could separate them. `bge-base-en-v1.5` with its query instruction puts relevant questions at ≥ 46% and off-topic ones mostly below 45%, and Gate 2 catches the rest.

**Don't trust the model's page numbers.** In testing, a fallback model cited the right fact with the wrong page. Each citation is now checked against the claim before it. Passages are scored on the words they share with that claim, weighted by squared inverse frequency, so specific terms like *"ambulance"* or *"1,500"* count and boilerplate like *"policy"* or *"insured"* barely does. A clearly better-supported page replaces the cited one, and the same scoring trims the source list to the passages actually used.

**Figures need their own check.** Word overlap alone once cited a USD 5,000 limit to the page describing the cover's conditions, because the sentence borrowed more words from there; the figure itself is in the schedule table on page 1. Now every number in a claim must appear on a cited page, and if it appears only on another retrieved page of the same document, that page is added (`[travel, pp. 1, 2]`). A check of 73 cited figures across eight broad and cross-document answers found none on the wrong page.

**Refuse cheaply, then refuse carefully.** Gate 1 is a single comparison on the user's own question, never on the LLM's rewrites. Gate 2 counts only a genuine refusal, so a good partial answer that notes a missing detail isn't thrown away.

**Designed for a free quota.** The free tier allows about 100 requests per day per model. That limit shaped the caching, the selective expansion and the model fallback. The UI shows which model answered and whether the answer was cached.

**Workspaces instead of accounts.** A public demo needs isolation but not logins. The UI keeps a random workspace id in the URL, uploads live under that id, and sample documents are shared and read-only.

---

## Limitations and roadmap

- [ ] **Scanned PDFs** are rejected today. Add OCR (Tesseract) at ingestion.
- [ ] **Hybrid retrieval.** BM25 alongside dense search, plus a cross-encoder re-ranker, for exact terms like clause numbers.
- [ ] **Claim-level faithfulness.** Replace phrase-based refusal detection and lexical citation checks with an NLI model.
- [ ] **Persistent storage.** Free hosting resets on restart, so uploads to the public demo are temporary by design.
- [ ] **Streaming answers** for long cross-document comparisons.

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Fix |
|---|---|
| Answers say "GROQ_API_KEY is not set" | Create `backend/.env` (locally) or add it under the app's Secrets (Streamlit Cloud). |
| "The language models are busy" | Every configured model hit its free-tier limit. Wait, or add models to `GROQ_FALLBACK_MODELS`. |
| UI shows "Backend unreachable" | Start uvicorn first, or fix the API URL under Settings in the sidebar. |
| Library is empty right after start | The samples are still indexing (about a minute on first start). Click Refresh. |
| TLS / `FileNotFoundError` from httpx on Windows + conda | Handled automatically: falls back to `certifi`'s certificate bundle. |
</details>

---

<p align="center">
  <sub>Built by <a href="https://github.com/sa-wasay125">sa-wasay125</a></sub>
</p>
