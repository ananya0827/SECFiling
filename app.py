"""Streamlit UI. Run: streamlit run app.py"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("STREAMLIT_WATCHER_TYPE", "none")

import streamlit as st

from sec_chatbot import (
    ask_question,
    build_vectorstore_from_url,
    get_10k_url,
    resolve_company_to_cik,
)

# Restrained, document-focused UI (works with Streamlit light & dark themes)
_UI_CSS = """
<style>
  .block-container {
    padding-top: 1.25rem !important;
    max-width: 52rem;
  }
  .block-container, [data-testid="stAppViewContainer"], section.main {
    overflow-x: clip;
  }
  [data-testid="stMarkdownContainer"], .stMarkdown, .stMarkdown p {
    overflow-wrap: anywhere;
    word-break: break-word;
    max-width: 100%;
  }
  .sec-doc-header {
    padding: 0 0 1.25rem 0;
    margin: 0 0 1.5rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.35);
  }
  .sec-doc-header h1 {
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.25;
    margin: 0 0 0.4rem 0;
    border: none;
  }
  .sec-doc-header .sec-meta {
    font-size: 0.875rem;
    line-height: 1.5;
    opacity: 0.72;
    margin: 0;
  }
  .sec-doc-header .sec-meta a {
    color: inherit;
    text-decoration: underline;
    text-underline-offset: 3px;
    text-decoration-color: rgba(128, 128, 128, 0.65);
  }
  .sec-doc-header .sec-meta a:hover {
    text-decoration-color: currentColor;
  }
  .sec-kicker {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.55;
    margin: 0 0 0.35rem 0;
  }
  .sec-section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.5;
    margin: 0 0 0.6rem 0;
  }
  .sec-transcript {
    margin-top: 0.25rem;
    padding: 0;
  }
  .sec-msg {
    margin-bottom: 1rem;
    padding: 1rem 1.05rem;
    border-radius: 4px;
    border: 1px solid rgba(128, 128, 128, 0.28);
    background: rgba(128, 128, 128, 0.06);
  }
  .sec-msg:last-child { margin-bottom: 0; }
  .sec-msg.q {
    border-left: 2px solid rgba(59, 130, 246, 0.75);
    padding-left: 1rem;
  }
  .sec-msg.a {
    border-left: 2px solid rgba(100, 116, 139, 0.65);
    padding-left: 1rem;
  }
  .sec-msg .sec-msg-hdr {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    opacity: 0.45;
    margin-bottom: 0.5rem;
  }
  .sec-msg .sec-msg-body {
    font-size: 0.97rem;
    line-height: 1.6;
    font-style: normal;
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  div[data-testid="stTextInput"] input,
  div[data-testid="stTextArea"] textarea {
    border-radius: 4px !important;
  }
  .stButton > button[kind="primary"] {
    border-radius: 4px;
    font-weight: 500;
    padding: 0.4rem 1rem;
  }
  div[data-testid="stAlert"] {
    border-radius: 4px;
  }
</style>
"""


def _inject_styles() -> None:
    st.markdown(_UI_CSS, unsafe_allow_html=True)


def _chat_bubble_html(role: str, content: str) -> str:
    cls = "q" if role == "user" else "a"
    label = "Your question" if role == "user" else "Response"
    safe = html.escape(content).replace("\n", "<br/>")
    return (
        f'<div class="sec-msg {cls}">'
        f'<div class="sec-msg-hdr">{label}</div>'
        f'<div class="sec-msg-body">{safe}</div></div>'
    )


_NO_10K_WARNING = (
    "No **Form 10-K** found for that period-end year. "
    "It may not be filed yet, or this issuer may not file a 10-K (for example, many foreign companies file **20-F** instead). "
    "This app only loads **10-K**—other forms are not searched."
)


st.set_page_config(page_title="SEC Filing Chat", layout="centered")
_inject_styles()

if st.session_state.get("display_name"):
    meta_parts = [
        f"Period-end year {html.escape(st.session_state.get('display_year', ''))}",
        f'<a href="{html.escape(st.session_state.get("filing_url", "#"))}" target="_blank" rel="noopener noreferrer">View on SEC.gov</a>',
    ]
    st.markdown(
        '<div class="sec-doc-header">'
        '<p class="sec-kicker">Form 10-K</p>'
        f'<h1>{html.escape(st.session_state["display_name"])}</h1>'
        f'<p class="sec-meta">{" · ".join(meta_parts)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="sec-doc-header">'
        '<p class="sec-kicker">Document Q&amp;A</p>'
        "<h1>SEC filing assistant</h1>"
        "<p class=\"sec-meta\">Select a company and reporting year, then ask questions about the filing text.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown('<p class="sec-section-label">Filing</p>', unsafe_allow_html=True)
fc1, fc2 = st.columns([2.2, 1], gap="medium")
with fc1:
    company = st.text_input(
        "Company",
        value="Apple",
        placeholder="Company, ticker, or CIK",
        help="Company name (e.g. Alphabet Inc, Google), or ticker (case-insensitive, e.g. googl, GOOGL), or CIK.",
    )
with fc2:
    year = st.text_input(
        "Period-end year",
        value="2023",
        help="Calendar year of the fiscal period-end date (SEC filenames use this date, e.g. aapl-20230930 for FY ending Sep 30, 2023).",
    )
load_clicked = st.button("Load filing", type="primary", use_container_width=True)

if load_clicked:
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("filing_url", None)
    st.session_state.pop("display_name", None)
    st.session_state.pop("display_year", None)
    st.session_state["messages"] = []

    cik, resolved_label = resolve_company_to_cik(company.strip() if company else "")
    if not cik:
        st.error(
            "Could not resolve that company. Try a different spelling, ticker, or CIK. "
            "SEC Mapping API requires a valid SEC_API_KEY."
        )
    else:
        with st.spinner("Fetching and indexing filing…"):
            try:
                url = get_10k_url(cik, year.strip())
                if not url:
                    st.warning(_NO_10K_WARNING)
                else:
                    st.session_state["vectorstore"] = build_vectorstore_from_url(url)
                    st.session_state["filing_url"] = url
                    st.session_state["display_name"] = resolved_label or company.strip()
                    st.session_state["display_year"] = year.strip()
                    st.rerun()
            except Exception as e:
                st.error(str(e))

st.divider()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if st.session_state.get("vectorstore"):
    st.markdown('<p class="sec-section-label">Question</p>', unsafe_allow_html=True)
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_area(
            "Ask a question",
            height=110,
            placeholder="What does the filing say about…",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Get answer")

    if submitted and question.strip():
        st.session_state["messages"].append(
            {"role": "user", "content": question.strip()}
        )
        try:
            with st.spinner("Generating answer…"):
                answer = ask_question(st.session_state["vectorstore"], question.strip())
            st.session_state["messages"].append(
                {"role": "assistant", "content": str(answer)}
            )
        except Exception as e:
            st.session_state["messages"].append(
                {"role": "assistant", "content": f"Error: {e}"}
            )
        st.rerun()

    if st.session_state.get("messages"):
        st.markdown(
            '<p class="sec-section-label">Conversation</p>', unsafe_allow_html=True
        )
        bubbles = "".join(
            _chat_bubble_html(m["role"], m["content"])
            for m in st.session_state["messages"]
        )
        st.markdown(
            f'<div class="sec-transcript">{bubbles}</div>',
            unsafe_allow_html=True,
        )

if not st.session_state.get("vectorstore"):
    st.caption("Choose a company and year above, then load the filing to begin.")
