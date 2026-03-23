"""
SEC filing RAG over the full 10-K HTML body (no Item-only slice).
Keys: SEC_API_KEY, HUGGINGFACEHUB_API_TOKEN in .env or environment.
"""
from __future__ import annotations

import csv
import difflib
import html
import os
import re
from pathlib import Path
from urllib.parse import quote, urljoin

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from huggingface_hub import InferenceClient
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from sec_api import MappingApi, QueryApi

os.environ.setdefault("STREAMLIT_WATCHER_TYPE", "none")

_ROOT = Path(__file__).resolve().parent
load_dotenv(_ROOT / ".env")

SEC_API_KEY = os.environ.get("SEC_API_KEY", "")
HF_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")
if HF_TOKEN:
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

USER_AGENT = "SECFilingBot/1.0 (educational)"

# Hugging Face Inference API (see https://huggingface.co/docs/huggingface_hub/guides/inference)
# Override in .env: HF_LLM_MODEL=org/model-name
HF_LLM_MODEL = os.environ.get("HF_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

queryApi = QueryApi(api_key=SEC_API_KEY) if SEC_API_KEY else None
mappingApi = MappingApi(api_key=SEC_API_KEY) if SEC_API_KEY else None

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_company_reference() -> dict:
    reference = {}
    path = _ROOT / "company_reference.csv"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base = row["name"].split()[0].lower()
            reference[base] = {"cik": row["cik"], "ticker": row["ticker"]}
    return reference


company_reference = load_company_reference()


def clean_text(text: str) -> str:
    """Normalize filing text; heal common iXBRL/HTML cases where words lose spaces."""
    text = html.unescape(text)
    try:
        text = text.encode().decode("unicode_escape")
    except Exception:
        pass
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\\u\d{4}", "", text)
    # Digit then letter (e.g. 5.2billion)
    text = re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)
    # camelCase (avoid splitting McDonald: only if lowercase not preceded by uppercase)
    text = re.sub(r"(?<![A-Z])([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_full_html_text(url: str) -> str:
    """Download the 10-K HTML and return all visible text (full filing, not a section slice)."""
    res = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
    res.raise_for_status()
    soup = BeautifulSoup(res.content, "html.parser")
    # iXBRL often wraps each token in tags; newline-only separator glues words — use spaces.
    text = soup.get_text(separator=" ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_vectorstore_from_url(htm_url: str):
    html_text = extract_full_html_text(htm_url)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1500, chunk_overlap=300
    ).split_text(clean_text(html_text))
    print(f"Chunked into {len(chunks)} sections.")
    return FAISS.from_texts(chunks, embeddings)


def _cik_from_reference_csv(name: str) -> tuple[str | None, str | None]:
    """Local CSV fallback: returns (cik, display_name) if matched."""
    name = name.lower().strip()
    if not name:
        return None, None
    if name in company_reference:
        row = company_reference[name]
        return row["cik"], f"{name.title()} ({row['ticker']})"
    for company, info in company_reference.items():
        if name in company:
            return info["cik"], f"{company.title()} ({info['ticker']})"
    match = difflib.get_close_matches(name, list(company_reference.keys()), n=1)
    if match:
        info = company_reference[match[0]]
        return info["cik"], f"{match[0].title()} ({info['ticker']})"
    return None, None


# Common brand / search terms that do not map cleanly via Mapping "name" (e.g. "GOOGLE" hits an ETF only).
_ALIAS_TO_TICKER: dict[str, str] = {
    "google": "GOOGL",
    "googl": "GOOGL",
}


def _is_etf_like_row(row: dict) -> bool:
    cat = (row.get("category") or "").upper()
    name = (row.get("name") or "").upper()
    if "ETF" in cat or "ETN" in cat or "EXCHANGE TRADED" in cat:
        return True
    if " ETF" in name or name.endswith(" ETF") or " ETN" in name:
        return True
    return False


def _rows_without_etf_like(rows: list) -> list:
    return [r for r in rows if r and not _is_etf_like_row(r)]


def _extract_ticker_from_parentheses(name: str) -> str | None:
    m = re.search(r"\(([A-Z]{1,5})\)", name or "")
    return m.group(1) if m else None


def _alias_ticker(user_input: str) -> str | None:
    key = user_input.strip().lower()
    if not key:
        return None
    if key in _ALIAS_TO_TICKER:
        return _ALIAS_TO_TICKER[key]
    first = key.split()[0]
    if first in _ALIAS_TO_TICKER:
        return _ALIAS_TO_TICKER[first]
    return None


def _resolve_ticker_via_mapping(ticker: str) -> tuple[str | None, str | None]:
    if not mappingApi:
        return None, None
    try:
        rows = mappingApi.resolve("ticker", ticker.upper())
        if not rows:
            return None, None
        r = rows[0]
        if r.get("cik"):
            return str(r["cik"]), r.get("name") or ticker.upper()
    except Exception:
        pass
    return None, None


def _pick_mapping_row(rows: list, hint: str) -> dict | None:
    if not rows:
        return None
    hint_l = hint.lower().strip()
    active = [r for r in rows if not r.get("isDelisted")]
    pool = active if active else rows
    non_etf = _rows_without_etf_like(pool)
    pool = non_etf if non_etf else pool
    for r in pool:
        if (r.get("name") or "").lower() == hint_l:
            return r
    for r in pool:
        n = (r.get("name") or "").lower()
        if hint_l in n or n in hint_l:
            return r
    common = [
        r
        for r in pool
        if "domestic common stock" in (r.get("category") or "").lower()
    ]
    if common:
        return common[0]
    return pool[0]


def resolve_company_to_cik(user_input: str) -> tuple[str | None, str | None]:
    """
    Resolve company name, ticker, or CIK to a CIK for EDGAR queries.
    Uses local company_reference.csv first, then sec-api Mapping API (name / ticker).
    Returns (cik, display_name_for_ui).
    """
    raw = (user_input or "").strip()
    if not raw:
        return None, None

    # Numeric CIK
    if re.fullmatch(r"\d{1,10}", raw):
        return str(int(raw)), f"CIK {int(raw)}"

    # Local CSV (first word), then name/ticker resolution
    token = raw.split()[0].lower() if raw.split() else ""
    cik, label = _cik_from_reference_csv(token)
    if not cik and raw:
        cik, label = _cik_from_reference_csv(raw.lower())

    # Brand alias -> ticker (e.g. google / GOOGLE -> GOOGL)
    if not cik and mappingApi:
        alias_tk = _alias_ticker(raw)
        if alias_tk:
            tk_cik, tk_label = _resolve_ticker_via_mapping(alias_tk)
            if tk_cik:
                return tk_cik, tk_label

    # Ticker symbols: 1–5 letters, case-insensitive (meta, META, TSLA)
    stripped = raw.strip()
    if not cik and mappingApi and re.fullmatch(r"[A-Za-z]{1,5}", stripped):
        tk_cik, tk_label = _resolve_ticker_via_mapping(stripped)
        if tk_cik:
            return tk_cik, tk_label

    if cik:
        return cik, label or raw

    # Mapping API by company name
    if mappingApi:
        try:
            path_value = quote(raw, safe="")
            rows = mappingApi.resolve("name", path_value)
            row = _pick_mapping_row(rows, raw)
            if row and row.get("cik"):
                return str(row["cik"]), row.get("name") or raw
            # Name search sometimes returns only an ETF whose title references the brand (e.g. "GOOGLE" -> ... GOOGLE (GOOGL) ETF)
            if rows and len(rows) == 1 and _is_etf_like_row(rows[0]):
                name0 = rows[0].get("name") or ""
                t = _extract_ticker_from_parentheses(name0)
                hint_word = raw.lower().strip().split()[0] if raw else ""
                if t and hint_word and hint_word in name0.lower():
                    tk_cik, tk_label = _resolve_ticker_via_mapping(t)
                    if tk_cik:
                        return tk_cik, tk_label
        except Exception:
            pass

    return None, None


def get_cik_from_name(name: str) -> str | None:
    """Backward-compatible: returns CIK only."""
    cik, _ = resolve_company_to_cik(name)
    return cik


def _period_yyyymmdd(period_of_report: str | None) -> str | None:
    """Turn '2023-09-30' into '20230930' (SEC primary-doc filename pattern)."""
    if not period_of_report:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", period_of_report.strip())
    if not m:
        return None
    return f"{m.group(1)}{m.group(2)}{m.group(3)}"


def _sec_htm_to_direct_archive(url: str) -> str:
    """Map ix viewer links to the underlying Archives/edgar .htm URL for plain HTTP fetch."""
    m = re.match(r"^https?://(?:[^/]+\.)?sec\.gov/ix\?doc=(.+)$", url, re.IGNORECASE)
    if not m:
        return url
    path = m.group(1).strip()
    if path.startswith("http"):
        return path
    return "https://www.sec.gov" + (path if path.startswith("/") else "/" + path)


def _pick_10k_htm_url(filing: dict) -> str | None:
    """
    Prefer the HTML whose path matches period-end (e.g. .../aapl-20230930.htm).
    Form 10-K only. Falls back to the first .htm on the filing, then index scraping.
    """
    por = filing.get("periodOfReport")
    ymd = _period_yyyymmdd(por) if por else None
    files = filing.get("documentFormatFiles") or []
    htm_urls: list[str] = []
    for f in files:
        u = (f.get("documentUrl") or "").strip()
        if re.search(r"\.html?$", u, re.IGNORECASE) and not u.lower().endswith(".txt"):
            htm_urls.append(u)

    def direct(u: str) -> str:
        return _sec_htm_to_direct_archive(u)

    def is_archive(u: str) -> bool:
        return "/Archives/edgar/data/" in u and "/ix?" not in u.split("?", 1)[0]

    if htm_urls and ymd:
        for u in htm_urls:
            d = direct(u)
            if ymd in d and is_archive(d):
                return d
        for u in htm_urls:
            d = direct(u)
            if ymd in d:
                return d
        for u in htm_urls:
            d = direct(u)
            if re.search(r"10[-_]?k", d, re.IGNORECASE):
                return d
        return direct(htm_urls[0])
    if htm_urls:
        for u in htm_urls:
            d = direct(u)
            if is_archive(d):
                return d
        return direct(htm_urls[0])

    index_url = filing.get("linkToHtml") or filing.get("linkToFilingDetails")
    if not index_url:
        return None
    try:
        res = requests.get(index_url, headers={"User-Agent": USER_AGENT}, timeout=120)
        res.raise_for_status()
        hrefs = re.findall(r'href="([^"]+\.htm[^"]*)"', res.text, re.IGNORECASE)
        candidates = [h for h in hrefs if re.search(r"10[-_]?k", h, re.IGNORECASE)]
        pool = candidates or hrefs
        if ymd:
            for h in pool:
                if ymd in h:
                    base = index_url.rsplit("/", 1)[0]
                    return urljoin(base + "/", h)
        if pool:
            base = index_url.rsplit("/", 1)[0]
            return urljoin(base + "/", pool[0])
    except Exception as e:
        print("Index scrape failed:", e)
    last = filing.get("linkToFilingDetails")
    return _sec_htm_to_direct_archive(last) if last else None


def get_10k_url(cik: str, year: str):
    """
    Resolve the primary HTML for Form 10-K only (period-of-report year).
    Does not search 20-F or other forms.
    """
    if not queryApi:
        raise RuntimeError("SEC_API_KEY is not set (check .env).")
    y = int(year)
    # Match by period-of-report (fiscal period end), same anchor as SEC doc names, e.g. aapl-20230930.htm.
    query_primary = {
        "query": {
            "query_string": {
                "query": (
                    f'cik:{int(cik)} AND formType:"10-K" '
                    f"AND periodOfReport:[{y}-01-01 TO {y}-12-31]"
                )
            }
        },
        "from": "0",
        "size": "5",
        "sort": [
            {"periodOfReport": {"order": "desc"}},
            {"filedAt": {"order": "desc"}},
        ],
    }
    # Last resort: acceptance-date window (misleading vs period-end filenames; avoid when possible).
    end_y = y + 1
    query_filed_fallback = {
        "query": {
            "query_string": {
                "query": (
                    f'cik:{int(cik)} AND formType:"10-K" '
                    f"AND filedAt:[{y}-01-01 TO {end_y}-12-31]"
                )
            }
        },
        "from": "0",
        "size": "5",
        "sort": [{"filedAt": {"order": "desc"}}],
    }
    try:
        results = queryApi.get_filings(query_primary)
        filings = results.get("filings") or []
        if not filings:
            results = queryApi.get_filings(query_filed_fallback)
            filings = results.get("filings") or []
        if not filings:
            return None
        filing = filings[0]
        url = _pick_10k_htm_url(filing)
        return url
    except Exception as e:
        print("Failed to fetch 10-K:", e)
        return None


def ask_question(vectorstore, question: str):
    if not HF_TOKEN:
        raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is not set (check .env).")
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a financial analyst assistant. Use the context below to answer the question concisely.
If not found, say: 'The filing does not explicitly mention that.'
Write in plain sentences with normal spaces between words and after punctuation. Do not use markdown italics or underscores.

Context:
{context}

Question: {question}
Answer:
""",
    )
    docs = vectorstore.similarity_search(question, k=4)
    if docs:
        print("Top retrieved context preview:\n", docs[0].page_content[:500], "...\n")

    context = "\n\n".join(d.page_content for d in docs) if docs else ""
    prompt = prompt_template.format(context=context, question=question)

    return _call_hf_inference(prompt)


def _call_hf_inference(prompt: str) -> str:
    """
    Prefer chat_completion (Serverless / router); fall back to text_generation.
    Token must allow Inference; some models require accepting the license on the Hub.
    """
    model = HF_LLM_MODEL
    client = InferenceClient(model=model, token=HF_TOKEN)
    errs: list[str] = []

    try:
        resp = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.2,
        )
        text = resp.choices[0].message.content
        if text and text.strip():
            return text.strip()
        errs.append("chat_completion returned empty text")
    except Exception as e:
        errs.append(f"chat_completion: {e!s}")

    try:
        out = client.text_generation(
            prompt,
            max_new_tokens=512,
            temperature=0.2,
            return_full_text=False,
        )
        if isinstance(out, str) and out.strip():
            return out.strip()
        if out:
            return str(out).strip()
        errs.append("text_generation returned empty")
    except Exception as e:
        errs.append(f"text_generation: {e!s}")

    raise RuntimeError(
        "Hugging Face inference failed. "
        + " | ".join(errs)
        + " — Use a token with Inference access at https://huggingface.co/settings/tokens ; "
        "accept the model license on the model page if it is gated; "
        "optionally set HF_LLM_MODEL in .env to a model your account can run."
    )


if __name__ == "__main__":
    comp = input("Company name, ticker (e.g. TSLA), or CIK:\n> ").strip()
    yr = input("Fiscal year (YYYY):\n> ").strip()
    if not comp or not re.fullmatch(r"\d{4}", yr or ""):
        print("Company and a 4-digit year are required.")
        raise SystemExit(1)

    cik, resolved = resolve_company_to_cik(comp)
    if not cik:
        print(f"Could not resolve company: {comp!r}. Check SEC_API_KEY and try again.")
        raise SystemExit(1)
    if resolved:
        print(f"Resolved: {resolved} (CIK {cik})")

    q = input("\nYour question about the filing:\n> ").strip()
    if not q:
        print("No question entered.")
        raise SystemExit(1)

    filing_url = get_10k_url(cik, yr)
    if not filing_url:
        print("Filing not submitted yet.")
        raise SystemExit(1)

    print(f"Filing found: {filing_url}")
    vectorstore = build_vectorstore_from_url(filing_url)
    answer = ask_question(vectorstore, q)
    print("Answer:", answer)
