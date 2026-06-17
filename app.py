import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import json
import streamlit as st

from sec_fetcher import load_company_reference, resolve_cik, get_10k_url, fetch_section, clean_text
from rag import build_vectorstore, build_retriever, run_rag
from evaluator import (Timer, score_retrieval, score_correctness,
                       mean_retrieval_score, hit_rate, answer_word_count, context_density)

st.set_page_config(page_title="SEC 10-K Analyst", page_icon="📊", layout="centered")
st.title("📊 SEC 10-K Filing Analyst")
st.caption("Natural language Q&A over SEC filings · hybrid retrieval · built-in eval metrics")
st.divider()

@st.cache_data
def get_company_ref():
    return load_company_reference()

@st.cache_data
def get_ground_truth():
    if os.path.exists("ground_truth.json"):
        with open("ground_truth.json") as f:
            return json.load(f)
    return []

company_ref  = get_company_ref()
ground_truth = get_ground_truth()

for key in ("vectorstore", "chunks", "loaded", "company", "year"):
    if key not in st.session_state:
        st.session_state[key] = None

# ── Filing selection (main page) ──────────────────────────────────────────────
col1, col2 = st.columns([2, 1])
with col1:
    company_input = st.text_input("Company name", placeholder="Apple, Tesla, Microsoft…")
with col2:
    year_input = st.selectbox("Fiscal year", [str(y) for y in range(2024, 2018, -1)])

load_btn = st.button("Load Filing", type="primary")

# ── Eval options (collapsed, out of the way) ──────────────────────────────────
with st.expander("Evaluation options"):
    show_chunks  = st.checkbox("Show retrieved chunks + relevance scores", value=True)
    show_latency = st.checkbox("Show latency breakdown", value=True)
    gt_input     = st.text_area(
        "Ground truth answer (optional — paste to score correctness)",
        placeholder="Expected answer…",
        height=100,
    )

st.divider()

# ── Load Filing ───────────────────────────────────────────────────────────────
if load_btn and company_input:
    timer = Timer()
    with st.spinner("Fetching and indexing filing…"):
        try:
            timer.start("fetch")
            cik = resolve_cik(company_input, company_ref)
            if not cik:
                st.error(f"Company **{company_input}** not found in reference list.")
                st.stop()
            url  = get_10k_url(cik, year_input)
            text = clean_text(fetch_section(url, "risk_factors"))
            timer.stop("fetch")

            timer.start("embed")
            vs, chunks = build_vectorstore(
                text,
                metadata={"company": company_input, "year": year_input},
            )
            timer.stop("embed")

            st.session_state.vectorstore = vs
            st.session_state.chunks      = chunks
            st.session_state.loaded      = True
            st.session_state.company     = company_input.title()
            st.session_state.year        = year_input

            lat = timer.report()
            st.success(
                f"Loaded **{len(chunks)} chunks** · "
                f"Fetch: {lat.get('fetch', '?')}s · Embed: {lat.get('embed', '?')}s"
            )
        except Exception as e:
            st.error(f"Failed to load filing: {e}")

# ── Q&A ───────────────────────────────────────────────────────────────────────
if st.session_state.loaded:
    st.subheader(f"{st.session_state.company} · {st.session_state.year} 10-K")

    gt_for_filing = [
        g for g in ground_truth
        if g["company"].lower() == (st.session_state.company or "").lower()
        and g["year"] == st.session_state.year
    ]
    if gt_for_filing:
        suggestions = [g["question"] for g in gt_for_filing]
        chosen = st.selectbox("Suggested questions", ["— type your own —"] + suggestions)
    else:
        chosen = "— type your own —"

    default_q = chosen if chosen != "— type your own —" else ""
    question  = st.text_input("Your question", value=default_q,
                               placeholder="What are the main risk factors?")
    ask_btn   = st.button("Ask", type="primary")

    if ask_btn and question:
        timer = Timer()
        with st.spinner("Thinking…"):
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

                scored_chunks = score_retrieval(question, source_docs)
                avg_score     = mean_retrieval_score(scored_chunks)
                rag_latency   = timer.report().get("retrieve_and_generate", 0)
                lat           = timer.report()

                effective_gt = gt_input.strip()
                if not effective_gt and chosen != "— type your own —":
                    match = next((g for g in gt_for_filing if g["question"] == question), None)
                    if match:
                        effective_gt = match["answer"]

                st.markdown("#### Evaluation Metrics")

                # Row 1 — retrieval & generation
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total latency", f"{rag_latency}s")
                c2.metric("Avg retrieval relevance", f"{avg_score:.0%}")
                c3.metric("Retrieval hit rate", f"{hit_rate(scored_chunks):.0%}",
                          help="% of retrieved chunks above 0.4 relevance threshold")
                c4.metric("Chunks retrieved", len(scored_chunks))

                # Row 2 — answer & context quality
                c5, c6, c7, c8 = st.columns(4)
                c5.metric("Answer length", f"{answer_word_count(answer)} words")
                c6.metric("Context density", f"{context_density(scored_chunks)}x",
                          help="Max / mean chunk score — higher means retrieval was focused")
                c7.metric("Fetch time", f"{lat.get('fetch', '?')}s")
                c8.metric("Embed time", f"{lat.get('embed', '?')}s")

                # Row 3 — correctness (only if ground truth available)
                if effective_gt:
                    correctness = score_correctness(answer, effective_gt)
                    st.markdown("---")
                    col_gt, _ = st.columns([1, 2])
                    col_gt.metric("Answer correctness vs ground truth", f"{correctness:.0%}")

                if show_chunks and scored_chunks:
                    with st.expander(f"Retrieved chunks ({len(scored_chunks)})"):
                        for i, chunk in enumerate(scored_chunks):
                            score = chunk["score"]
                            label = "🟢" if score > 0.7 else "🟡" if score > 0.5 else "🔴"
                            st.markdown(f"**Chunk {i+1}** {label} `{score:.0%}` relevance")
                            st.text(chunk["text"] + "…")
                            if i < len(scored_chunks) - 1:
                                st.divider()

                if show_latency:
                    with st.expander("Latency breakdown"):
                        for step, t in timer.report().items():
                            st.metric(step.replace("_", " ").title(), f"{t}s")

            except Exception as e:
                st.error(f"Error during Q&A: {e}")
