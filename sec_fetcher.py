import re
import html
import difflib
import csv
import requests
from bs4 import BeautifulSoup
from sec_api import QueryApi
from config import SEC_API_KEY

queryApi = QueryApi(api_key=SEC_API_KEY)

SECTIONS = {
    "risk_factors": ("item 1a", "item 2"),
    "business":     ("item 1",  "item 1a"),
    "mda":          ("item 7",  "item 7a"),
    "full":         (None,      None),
}


def load_company_reference(path="company_reference.csv"):
    reference = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["name"].split()[0].lower()
            reference[key] = {"cik": row["cik"], "ticker": row["ticker"]}
    return reference


def resolve_cik(name: str, reference: dict) -> str | None:
    name = name.lower().strip()
    if name in reference:
        return reference[name]["cik"]
    for key, info in reference.items():
        if name in key:
            return info["cik"]
    match = difflib.get_close_matches(name, reference.keys(), n=1)
    return reference[match[0]]["cik"] if match else None


def get_10k_url(cik: str, year: str) -> str:
    query = {
        "query": {
            "query_string": {
                "query": f'cik:{int(cik)} AND formType:"10-K" AND filedAt:[{year}-01-01 TO {year}-12-31]'
            }
        },
        "from": "0",
        "size": "1",
        "sort": [{"filedAt": {"order": "desc"}}],
    }
    results = queryApi.get_filings(query)
    filing = results["filings"][0]
    index_url = filing["linkToFilingDetails"]

    res = requests.get(index_url, headers={"User-Agent": "SECFilingAnalyst/1.0 ananya0827@gmail.com"})
    matches = re.findall(r'href="([^"]*10-k[^"]*\.htm)"', res.text, re.IGNORECASE)
    if matches:
        base = index_url.rsplit("/", 1)[0]
        return f"{base}/{matches[0]}"
    return index_url


def fetch_section(url: str, section: str = "risk_factors") -> str:
    res = requests.get(url, headers={"User-Agent": "SECFilingAnalyst/1.0 ananya0827@gmail.com"}, timeout=30)
    soup = BeautifulSoup(res.content, "html.parser")
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n{2,}", "\n", text)
    lower = text.lower()

    start_marker, end_marker = SECTIONS.get(section, (None, None))
    if start_marker:
        # Walk all occurrences and find the one that is the actual section body:
        # - Not a cross-reference ("item Xa of this form")
        # - Not a TOC entry (TOC entries have the NEXT item header within 300 chars)
        # - Has real sentence content (multiple periods) within 800 chars
        next_item = {"item 1a": "item 1b", "item 1": "item 1a", "item 7": "item 7a"}.get(start_marker)
        start = -1
        pos = 0
        while True:
            idx = lower.find(start_marker, pos)
            if idx == -1:
                break
            window = lower[idx: idx + 400]
            # Skip cross-references
            if lower[idx: idx + len(start_marker) + 4].endswith(" of ") or " of this" in lower[idx: idx + len(start_marker) + 8]:
                pos = idx + 1
                continue
            # Skip TOC entries: next section header appears within 400 chars
            if next_item and next_item in window:
                pos = idx + 1
                continue
            # Require at least 3 sentence-ending periods in the next 800 chars (real content)
            body = text[idx: idx + 800]
            if body.count(".") >= 3:
                start = idx
                break
            pos = idx + 1

        if start != -1:
            end = lower.find(end_marker, start + 1000) if end_marker else -1
            if end != -1:
                return text[start:end]
            return text[start: start + 60_000]
    mid = len(text) // 2
    return text[mid: mid + 60_000]


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
