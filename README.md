# SEC Filing Chat (RAG)

A small Python app that loads a company’s **Form 10-K** from the SEC, indexes the **full filing HTML** with embeddings, and answers questions using retrieval + a Hugging Face **Inference API** model. The UI is a **Streamlit** chat. (Only **10-K** is supported—not 20-F or other forms.)

---

## What this project does

1. **Resolve a company** to a CIK using `company_reference.csv`, then [sec-api](https://sec-api.io) **Mapping** (name / ticker) with sensible fallbacks (e.g. “Google” → Alphabet / `GOOGL`).
2. **Find the Form 10-K** for a calendar **year** using sec-api **Query** with **`periodOfReport`** (fiscal period end), aligned with SEC document naming, not only filing acceptance date.
3. **Download** the primary HTML from EDGAR, extract text (with spacing fixes for iXBRL-heavy HTML), **chunk** it, and build a **FAISS** vector store with **sentence-transformers/all-MiniLM-L6-v2** embeddings.
4. **Answer questions** by retrieving top-k chunks and prompting an LLM via **`huggingface_hub.InferenceClient`** (chat completion, then text generation fallback).

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    Co[Company / ticker / CIK]
    Yr[Year]
    Q[Question]
  end
  subgraph pipeline [Pipeline]
    Map[Resolve CIK]
    Fil[Find 10-K URL]
    Idx[Index FAISS]
    R[Retrieve chunks]
    L[LLM answer]
  end
  Co --> Map
  Yr --> Fil
  Map --> Fil
  Fil --> Idx
  Idx --> R
  Q --> R
  R --> L
```

---

## Repository layout

| Path | Purpose |
|------|---------|
| `sec_chatbot.py` | Core logic: EDGAR fetch, text cleaning, vector store, company resolution, `get_10k_url`, `ask_question`. |
| `app.py` | Streamlit UI: load filing, chat, styling. |
| `company_reference.csv` | Local CIK/ticker hints for common names. |
| `req.txt` | Pip dependencies (torch, langchain pieces, FAISS, streamlit, sec-api, etc.). |
| `.env.example` | Template for API keys. |
| `eval.py` | Lightweight evaluation script. |
| `eval_cases.json` | Default test cases for `eval.py`. |

---

## Setup

### 1. Python environment

Use Python 3.9+ (3.11–3.13 work with the pinned stack in `req.txt`).

```bash
cd SECFiling
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r req.txt
```

### 2. API keys (`.env`)

Copy `.env.example` to `.env` and fill in:

| Variable | Required for | Notes |
|----------|----------------|-------|
| `SEC_API_KEY` | sec-api Query + Mapping | [sec-api.io](https://sec-api.io) — find 10-K and resolve tickers beyond the CSV. |
| `HUGGINGFACEHUB_API_TOKEN` | Answers | Hugging Face token with **Inference** access; accept model license if gated. |
| `HF_LLM_MODEL` | Optional | Overrides default `mistralai/Mistral-7B-Instruct-v0.2`. |

### 3. Run the app

```bash
streamlit run app.py
```

Pick a **company**, **year** (calendar year of the **fiscal period-end** in the filing name), click **Load filing**, then ask questions.

---

## How “year” works

The 10-K is selected by **`periodOfReport`** in the chosen calendar year (e.g. Apple FY ending Sep 30, 2023 → `aapl-20230930.htm`). That is **not** the same as “filed in 2024” — the app intentionally keys off **period end**, not only `filedAt`.

---

## Evaluation (`eval.py`)

Automated checks help track regressions in resolution, URL discovery, and retrieval quality (without needing manual scoring of free-text answers).

### What gets measured

1. **Company resolution** — Does `resolve_company_to_cik` return the expected CIK for canned inputs?
2. **10-K URL** — Does `get_10k_url` return a URL containing expected fragments (e.g. `aapl-20230930`)?
3. **Retrieval** — For each test question, do **at least** `min_hits` of the listed **keywords** appear in the **combined text of the top-k** retrieved chunks? (Simple overlap proxy for “relevant context retrieved.”)

Optional:

4. **`--with-llm`** — One end-to-end `ask_question` smoke test (uses HF quota).

### Commands

```bash
# Full eval (downloads filing, builds FAISS — slower)
python eval.py

# Skip retrieval (resolution + URL only; faster)
python eval.py --skip-retrieval

# Custom cases file
python eval.py --cases my_cases.json

# Include one LLM call
python eval.py --with-llm
```

Edit **`eval_cases.json`** to add companies, years, questions, and **keyword** lists. CIKs in JSON can be written with or without leading zeros; the script normalizes them.

### Limits of this evaluation

- **Keyword overlap** does not prove factual correctness or good summarization — only that retrieval surfaced chunks containing those terms.
- For rigorous benchmarks you’d add human labels, exact answer spans, or a separate LLM-judge — out of scope for this small harness.

---

## Configuration tips

- **Different LLM**: set `HF_LLM_MODEL` in `.env` to a model your account can run on Inference.
- **Heavier retrieval**: In `sec_chatbot.py`, `similarity_search(..., k=4)` and chunk size/overlap can be tuned.

---

## Legal / usage

This tool is for **educational** use. SEC filings are public; still respect [SEC fair access policies](https://www.sec.gov/os/accessing-edgar-data) and sec-api / Hugging Face terms. Not financial advice.

---

## Troubleshooting

| Symptom | Things to check |
|---------|-------------------|
| “SEC_API_KEY is not set” | `.env` in project root, key present, restart app. |
| No 10-K warning | Issuer may not file **10-K** (e.g. foreign companies often use **20-F**); this app does not load non–10-K forms. Or try another year. |
| HF inference errors | Token permissions, model license on Hub, `HF_LLM_MODEL` valid for Inference. |
| Mashed words in old runs | Reload filing after updating text extraction; chunks are rebuilt on load. |

---

## GitHub

The repo is set up with **`.gitignore`** so `.env` and `.venv` are not committed. Copy **`.env.example`** to **`.env`** on any machine and add your keys.

1. Create a new empty repository on [GitHub](https://github.com/new) (no README/license if you already have them locally).
2. From this project folder:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

3. **Never** commit `.env` or paste API keys into GitHub issues or README.

To run the app after cloning: `python -m venv .venv`, `pip install -r req.txt`, copy `.env.example` → `.env`, then `streamlit run app.py`.

**Hosting the live app** (Streamlit in the browser for others) is separate: use [Streamlit Community Cloud](https://streamlit.io/cloud) (connect the repo, add secrets in the dashboard) or any server with Python. The GitHub repo holds the code; secrets stay in the host’s environment.
