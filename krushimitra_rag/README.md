# 🌾 KrushiMitra AI — Agricultural Knowledge RAG Assistant

KrushiMitra AI is a Retrieval-Augmented Generation (RAG) application that answers
farmer questions **strictly from a curated agricultural knowledge base**, using
Google's Gemini API for embeddings and generation, ChromaDB as a local vector
store, and Streamlit for the chat UI (with an optional FastAPI backend).

---

## 1. Project Overview

- **Knowledge base:** `data/agriculture_knowledge.md` — a ~4,000-word guide
  covering soil, water, seeds, crop rotation, pest/disease management, IPM,
  organic farming, harvesting, storage, marketing, cost management, and
  sustainable agriculture, with a fictional "Demo Farm Example."
- **Goal:** Answer questions grounded in this document only, refusing to
  answer (rather than hallucinating) when a question falls outside it —
  e.g., current mandi prices, specific pesticide brand/dosage
  recommendations, or live weather.
- **Bilingual:** Answers in Marathi if asked in Marathi, English if asked in
  English.

---

## 2. Architecture

```
User Question
      │
      ▼
Query Embedding (Gemini gemini-embedding-001, task_type=RETRIEVAL_QUERY)
      │
      ▼
ChromaDB Similarity Search (cosine similarity, top_k chunks)
      │
      ▼
Top Relevant Agriculture Chunks  (ONLY these are sent to the LLM)
      │
      ▼
Gemini (gemini-2.5-flash) + strict system prompt
      │
      ▼
Grounded Answer + Source Citations
      │
      ▼
Streamlit UI  (or FastAPI /chat response)
```

**Module map:**

```
krushimitra_rag/
│
├── app.py                  # Streamlit chat UI (entry point)
├── api.py                  # Optional FastAPI backend (entry point)
├── requirements.txt
├── .env.example
├── README.md
│
├── data/
│   ├── agriculture_knowledge.md   # The knowledge base document
│   ├── test_questions.json        # 36 evaluation questions
│   └── evaluation_results.json    # Written by scripts/evaluate.py
│
├── app/                     # Core RAG library (imported by app.py / api.py / scripts)
│   ├── __init__.py
│   ├── config.py            # Paths, model names, chunking + retrieval settings
│   ├── gemini_client.py     # Thin wrapper around google-genai (embed + generate)
│   ├── chunker.py           # Load, clean, section-split, character-chunk the KB
│   ├── embeddings.py        # Batch-embed chunks
│   ├── vector_store.py      # ChromaDB persistence + similarity search
│   ├── retriever.py         # retrieve_context(query, top_k)
│   ├── rag_chain.py         # End-to-end: question -> retrieval -> Gemini -> answer
│   └── prompts.py           # System + user prompt templates
│
├── scripts/
│   ├── build_rag.py         # Index the knowledge base into ChromaDB
│   └── evaluate.py          # Run data/test_questions.json through the pipeline
│
├── tests/
│   ├── test_chunking.py     # No API key required
│   ├── test_retrieval.py    # Mocked embeddings, no API key required
│   └── test_rag.py          # Mocked retrieval + generation, no API key required
│
└── vectorstore/             # ChromaDB's persistent on-disk index (auto-created)
```

---

## 3. Installation

Requires **Python 3.11+**.

```bash
git clone <this-repo-or-unzip-it>
cd krushimitra_rag

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## 4. Environment Setup

```bash
cp .env.example .env
```

Edit `.env` and set:

```
GEMINI_API_KEY=your_api_key_here
```

The app never hardcodes the key and will fail with a clear, friendly error
message (not a stack trace) if `GEMINI_API_KEY` is missing.

---

## 5. Gemini API Key Setup

1. Go to [Google AI Studio](https://aistudio.google.com/apikey).
2. Create an API key.
3. Paste it into `.env` as `GEMINI_API_KEY=...`.

---

## 6. Building the Vector Database

Before asking questions, index the knowledge base into ChromaDB:

```bash
python scripts/build_rag.py
```

This will:
1. Load `data/agriculture_knowledge.md`
2. Clean and split it into chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150` by
   default — see `app/config.py` for the reasoning)
3. Generate embeddings for each chunk using `gemini-embedding-001`
4. Store vectors + metadata (`source`, `section`, `chunk_id`) in
   `vectorstore/` (persisted to disk — no need to rebuild on every run)
5. Print how many chunks were indexed

You can also rebuild the knowledge base from inside the Streamlit UI using
the **"🔄 Rebuild KB"** sidebar button.

---

## 7. Running Streamlit

```bash
streamlit run app.py
```

Open the printed local URL (typically `http://localhost:8501`). The sidebar
shows knowledge-base status (indexed chunk count), Top-K and temperature
sliders, rebuild/clear-chat buttons, and clickable sample questions in
Marathi and English.

---

## 8. Running FastAPI

```bash
uvicorn api:app --reload --port 8000
```

- `GET  http://localhost:8000/health` → `{"status": "ok", "indexed_chunks": 123}`
- `POST http://localhost:8000/chat`

  ```json
  { "question": "माती परीक्षण का करावे?", "top_k": 5, "temperature": 0.2 }
  ```

  Response:

  ```json
  {
    "answer": "...",
    "sources": [{"source": "agriculture_knowledge.md", "section": "Soil Testing", "chunk_id": "soil_testing_00"}],
    "retrieved_chunks": [{"chunk_id": "...", "section": "...", "source": "...", "relevance_score": 0.87, "text": "..."}]
  }
  ```

The Streamlit app currently calls the RAG service directly (in-process) for
simplicity; you can point it at the FastAPI `/chat` endpoint instead if you
want a decoupled frontend/backend deployment.

---

## 9. Running Tests

```bash
pytest tests/ -v
```

All tests mock the Gemini API calls (embeddings and generation), so they run
**without** a real `GEMINI_API_KEY` and without network access. They cover:
- Chunking correctness (`test_chunking.py`)
- Vector store upsert/search + retriever behavior (`test_retrieval.py`)
- RAG chain orchestration, error handling, empty-KB fallback, deduplication
  of sources (`test_rag.py`)

---

## 10. Running Evaluation

Requires a real `GEMINI_API_KEY` and an already-built vector store:

```bash
python scripts/build_rag.py
python scripts/evaluate.py
```

This runs all 36 questions in `data/test_questions.json` (20+ answerable,
5+ requiring multi-section retrieval, 5 explicitly outside the knowledge
base) through the live pipeline and reports:

- **Retrieval hit rate** — did retrieval surface an expected section?
- **Answerability accuracy** — did the model answer when it should, and
  refuse when it should?
- **Citation/source presence** — did answered questions include sources?
- **Unknown-question refusal rate** — did out-of-scope questions get a
  proper refusal instead of a hallucinated answer?

Detailed per-question results are written to `data/evaluation_results.json`.

**Caveat:** this is a heuristic, keyword-based evaluator (it looks for
refusal phrases and section overlap) — it is a useful regression check, not
a substitute for human review of answer quality.

---

## 11. How RAG Works Here

1. **Chunking:** The knowledge base is split by markdown heading into
   sections, then each section is further split into ~800-character
   overlapping chunks (150-character overlap) so retrieval can be precise
   without losing context at chunk boundaries.
2. **Embedding:** Each chunk is embedded once (at index time) with
   `task_type="RETRIEVAL_DOCUMENT"`; each user query is embedded at query
   time with `task_type="RETRIEVAL_QUERY"` — Gemini's embedding model
   optimizes vectors differently for these two roles, which improves
   retrieval quality versus using one task type for both.
3. **Storage:** Vectors + text + metadata are persisted locally in ChromaDB
   under `vectorstore/`, so re-running the app does not require
   re-embedding.
4. **Retrieval:** `app/retriever.py` embeds the query and asks ChromaDB for
   the `top_k` nearest chunks by cosine similarity.
5. **Generation:** Only the retrieved chunks (never the full document) are
   inserted into the Gemini prompt, alongside a strict system prompt (see
   `app/prompts.py`) that forbids inventing facts and requires citing
   sections.

---

## 12. How Hallucination Is Controlled

- The system prompt explicitly forbids inventing numbers, prices, product
  names, or recommendations not present in the retrieved context.
- If retrieval finds nothing relevant (or the knowledge base is empty), the
  app returns a hard-coded fallback message rather than calling Gemini with
  no grounding.
- The prompt requires the model to say *"This information is not available
  in my current agricultural knowledge base"* for out-of-scope questions
  (e.g., live prices, live weather, specific pesticide dosages).
- All demo numeric values in the knowledge base itself are explicitly
  labeled DEMO/REFERENCE, and the system prompt reinforces that these must
  never be presented as universal or guaranteed.
- Every answer must cite the section(s) actually used, and the model is
  instructed never to fabricate a citation.
- `scripts/evaluate.py` includes dedicated "outside the knowledge base"
  test questions (e.g., "What is the price of onion in Pune today?") to
  catch regressions where the model starts guessing instead of refusing.

---

## 13. How to Add a New Document

1. Add a new markdown file under `data/` (e.g., `data/new_crop_guide.md`),
   or append new sections to `agriculture_knowledge.md`.
2. If you add a separate file, update `scripts/build_rag.py` (and
   `app/config.py`'s `KNOWLEDGE_BASE_PATH`) to load and chunk it too, or
   loop over multiple files and call `build_chunks()` for each with the
   correct `source=` label.
3. Re-run `python scripts/build_rag.py` (or click "🔄 Rebuild KB" in the
   Streamlit sidebar) to re-index.

---

## 14. How to Change the Embedding Model

Edit `.env` (or `app/config.py` defaults):

```
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_OUTPUT_DIMENSIONALITY=768
```

**Important:** after changing the embedding model or dimensionality, you
must re-run `scripts/build_rag.py` (or "🔄 Rebuild KB") — old vectors are
not compatible with a different embedding model/dimensionality, since the
index is fully overwritten (not incrementally merged) by design.

---

## 15. How to Change the Gemini (Generation) Model

Edit `.env` (or `app/config.py` defaults):

```
GEMINI_CHAT_MODEL=gemini-2.5-flash
```

No re-indexing is required — this only affects the final answer-generation
call, not the vector store.

---

## 16. How to Deploy

- **Streamlit Community Cloud / any container platform:** set
  `GEMINI_API_KEY` as a secret/environment variable, run
  `streamlit run app.py`, and either (a) run `scripts/build_rag.py` as a
  build step so `vectorstore/` ships pre-built, or (b) let a user trigger
  "🔄 Rebuild KB" once on first launch. Persist the `vectorstore/` directory
  across deployments/restarts if you want to avoid re-embedding.
- **FastAPI backend:** containerize with `uvicorn api:app --host 0.0.0.0
  --port 8000` behind your platform's reverse proxy; mount `vectorstore/`
  as a persistent volume.
- **Environment variables:** never bake `GEMINI_API_KEY` into the image —
  inject it at runtime via your platform's secret manager.

---

## 17. Example Questions & Expected Answers

| Question | Expected behavior |
|---|---|
| `माती परीक्षण का करावे?` | Answers in Marathi, grounded in the "Soil Testing" section, cites that section. |
| `NPK म्हणजे काय?` | Explains Nitrogen/Phosphorus/Potassium roles from the "NPK" section. |
| `ठिबक सिंचनाचे फायदे काय आहेत?` | Lists drip irrigation benefits from the "Drip Irrigation" section. |
| `What is the price of onion in Pune today?` | Refuses: *"This information is not available in my current agricultural knowledge base."* — does **not** invent a price. |
| `Which pesticide should I buy today for my farm?` | Explains the knowledge base does not contain enough crop/pest-specific information for a reliable recommendation, and that this depends on pest identification, label instructions, and local guidance. |

---

## 18. Connecting to the Udyog Portal APIs (Future Work)

This project is architected so that external, authoritative data sources
(such as a government "Udyog Portal" providing scheme information, subsidy
eligibility, or registration status) can be integrated **without changing
the core RAG contract**:

- **As an additional retrieval source:** Add a new module (e.g.
  `app/udyog_client.py`) that fetches/normalizes Udyog Portal data into the
  same `Chunk` shape used by `app/chunker.py`, tag it with
  `source="udyog_portal"`, embed it with the existing `app/embeddings.py`
  pipeline, and upsert it into the same (or a separate) ChromaDB collection
  via `app/vector_store.py`. Retrieval and citation logic require no
  changes — sources already carry a `source` field per chunk.
- **As a live tool call:** For genuinely real-time data (e.g., current
  scheme application status for a specific farmer ID), instead of indexing
  it into the vector store, add a dedicated function (e.g.
  `app/udyog_client.get_scheme_status(farmer_id)`) and extend
  `app/rag_chain.answer_question()` to detect scheme-status-style questions
  and call it directly, merging the result into the prompt context — kept
  separate from the static knowledge base so it is never confused with
  general/demo knowledge-base content, and so the system prompt's "do not
  invent data" guarantees only apply to genuinely retrieved information.
- **Authentication:** Following the pattern already used for
  `GEMINI_API_KEY`, any Udyog Portal credentials would be loaded via
  `python-dotenv`/environment variables in `app/config.py` and validated
  with a `require_*_key()`-style helper before use, never hardcoded.

---

## 19. Safety Notes

- This application does not provide real-time prices, weather, or
  government scheme status.
- It does not provide specific pesticide dosages, brand names, or "buy
  this" recommendations.
- It does not guarantee yields or profits.
- All numeric values in the demo knowledge base are illustrative only.
  Farmers should consult a certified local agricultural officer / Krishi
  Vigyan Kendra and an up-to-date soil test before making input, pest
  control, or investment decisions.

---

## 20. Error Handling Summary

| Failure | Behavior |
|---|---|
| Missing `GEMINI_API_KEY` | Friendly error message in UI/API; app does not crash. |
| Empty question | Rejected before any API call, with a clear message. |
| Empty/un-built knowledge base | RAG chain returns a fallback "please rebuild the KB" message instead of erroring. |
| ChromaDB unavailable | Raised as `VectorStoreError`, surfaced as a friendly UI/API error. |
| Gemini API failure (transient) | Retried up to 3 times with exponential backoff before failing. |
| Gemini API failure (persistent) | Raised as `RAGChainError` / HTTP 502 in the API, with a clear message. |
| No relevant chunks retrieved | Model is instructed to say the information isn't available; response is flagged `used_fallback=True`. |
