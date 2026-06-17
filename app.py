import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import json
import streamlit as st

from sec_fetcher import load_company_reference, resolve_cik, get_10k_url, fetch_section, clean_text
from rag import build_vectorstore, build_retriever, run_rag
from evaluator import Timer, score_retrieval, score_correctness, mean_retrieval_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="SEC 10-K Analyst", page_icon="📊", layout="wide")
st.title("📊 SEC 10-K Filing Analyst")
st.caption("Natural language Q&A over SEC filings · hybrid retrieval · built-in eval metrics")

# ── Load static data ─────────────────────────────────────────────────────────
@st.cache_data
def get_company_ref():
    return load_company_reference()

@st.cache_data
def get_ground_truth():
    if os.path.exists("ground_truth.json"):
        with open("ground_truth.json") as f:
            return json.load(f)
    return []

company_ref = get_company_ref()
ground_truth = get_ground_truth()

SECTION_LABELS = {
    "risk_factors": "Risk Factors (Item 1A)",
    "mda":          "MD&A (Item 7)",
    "business":     "Business Overview (Item 1)",
    "full":         "Full Filing",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filing Selection")
    company_input = st.text_input("Company name", placeholder="Apple, Tesla, Microsoft…")
    year_input    = st.selectbox("Fiscal year", [str(y) for y in range(2024, 2018, -1)])
    section_input = st.selectbox("Section", list(SECTION_LABELS.keys()),
                                 format_func=lambda k: SECTION_LABELS[k])
    load_btn = st.button("Load Filing", type="primary", use_container_width=True)

    st.divider()
    st.header("Evaluation Options")
    show_chunks  = st.checkbox("Show retrieved chunks + scores", value=True)
    show_latency = st.checkbox("Show latency breakdown", value=True)
    gt_input     = st.text_area(
        "Ground truth answer (optional)",
        placeholder="Paste an expected answer to score correctness…",
        height=120,
    )

    # Auto-fill ground truth from JSON if available
    if company_input and year_input:
        auto_gt = [
            g for g in ground_truth
            if g["company"].lower() == company_input.lower().strip()
            and g["year"] == year_input
        ]
        if auto_gt:
            st.info(f"{len(auto_gt)} ground-truth Q&A pair(s) available for this filing.")

# ── Session state ─────────────────────────────────────────────────────────────
for key in ("vectorstore", "chunks", "loaded", "company", "year"):
    if key not in st.session_state:
        st.session_state[key] = None

# ── Load Filing ───────────────────────────────────────────────────────────────
if load_btn and company_input:
    timer = Timer()
    with st.spinner("Fetching filing from SEC EDGAR…"):
        try:
            timer.start("fetch")
            cik = resolve_cik(company_input, company_ref)
            if not cik:
                st.error(f"Company **{company_input}** not found in reference list.")
                st.stop()
            url  = get_10k_url(cik, year_input)
            text = clean_text(fetch_section(url, section_input))
            timer.stop("fetch")

            timer.start("embed")
            vs, chunks = build_vectorstore(
                text,
                metadata={"company": company_input, "year": year_input, "section": section_input},
            )
            timer.stop("embed")

            st.session_state.vectorstore = vs
            st.session_state.chunks      = chunks
            st.session_state.loaded      = True
            st.session_state.company     = company_input.title()
            st.session_state.year        = year_input

            lat = timer.report()
            st.success(
                f"Loaded **{len(chunks)} chunks** from {company_input.title()} {year_input} 10-K · "
                f"Fetch: {lat.get('fetch', '?')}s · Embed: {lat.get('embed', '?')}s"
            )
        except Exception as e:
            st.error(f"Failed to load filing: {e}")

# ── Q&A Interface ─────────────────────────────────────────────────────────────
if st.session_state.loaded:
    st.subheader(f"{st.session_state.company} · {st.session_state.year} 10-K")

    # Auto-suggest questions from ground truth
    gt_for_filing = [
        g for g in ground_truth
        if g["company"].lower() == (st.session_state.company or "").lower()
        and g["year"] == st.session_state.year
    ]
    if gt_for_filing:
        suggestions = [g["question"] for g in gt_for_filing]
        chosen = st.selectbox("Suggested questions (from eval set)", ["— type your own —"] + suggestions)
    else:
        chosen = "— type your own —"

    default_q = chosen if chosen != "— type your own —" else ""
    question = st.text_input("Your question", value=default_q,
                             placeholder="What are the main risk factors?")

    ask_btn = st.button("Ask", type="primary")

    if ask_btn and question:
        timer = Timer()
        with st.spinner("Retrieving and generating answer…"):
            try:
                retriever = build_retriever(st.session_state.vectorstore, st.session_state.chunks)

                timer.start("retrieve_and_generate")
                result = run_rag(retriever, question)
                timer.stop("retrieve_and_generate")

                answer      = result.get("result", "").strip()
                source_docs = result.get("source_documents", [])

                st.markdown("### Answer")
                st.write(answer)
                st.divider()

                # ── Eval columns ─────────────────────────────────────────────
                scored_chunks = score_retrieval(question, source_docs)
                avg_score     = mean_retrieval_score(scored_chunks)
                rag_latency   = timer.report().get("retrieve_and_generate", 0)

                col1, col2, col3 = st.columns(3)
                col1.metric("Generation latency", f"{rag_latency}s")
                col2.metric("Avg retrieval relevance", f"{avg_score:.0%}")

                # Correctness: prefer sidebar input, else match from ground truth
                effective_gt = gt_input.strip()
                if not effective_gt and chosen != "— type your own —":
                    match = next((g for g in gt_for_filing if g["question"] == question), None)
                    if match:
                        effective_gt = match["answer"]

                if effective_gt:
                    correctness = score_correctness(answer, effective_gt)
                    col3.metric("Answer correctness", f"{correctness:.0%}")

                # ── Retrieved chunks ─────────────────────────────────────────
                if show_chunks and scored_chunks:
                    with st.expander(f"Retrieved chunks ({len(scored_chunks)})"):
                        for i, chunk in enumerate(scored_chunks):
                            score = chunk["score"]
                            label = "🟢" if score > 0.7 else "🟡" if score > 0.5 else "🔴"
                            st.markdown(f"**Chunk {i+1}** {label} relevance: `{score:.0%}`")
                            st.text(chunk["text"] + "…")
                            if i < len(scored_chunks) - 1:
                                st.divider()

                # ── Latency breakdown ────────────────────────────────────────
                if show_latency:
                    with st.expander("Latency breakdown"):
                        for step, t in timer.report().items():
                            st.metric(step.replace("_", " ").title(), f"{t}s")

            except Exception as e:
                st.error(f"Error during Q&A: {e}")

else:
    st.info("Select a company and year in the sidebar, then click **Load Filing** to begin.")

    st.markdown("""
    **How it works**
    1. Fetches the 10-K filing directly from SEC EDGAR via the SEC API
    2. Extracts the requested section (e.g. Risk Factors) and chunks the text
    3. Builds a hybrid retriever: dense FAISS embeddings + BM25 keyword search
    4. Generates an answer using Mistral-7B via HuggingFace Inference API
    5. Scores the answer on retrieval relevance and (optionally) correctness vs. ground truth
    """)
