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

    res = requests.get(index_url, headers={"User-Agent": "Mozilla/5.0"})
    matches = re.findall(r'href="([^"]*10-k[^"]*\.htm)"', res.text, re.IGNORECASE)
    if matches:
        base = index_url.rsplit("/", 1)[0]
        return f"{base}/{matches[0]}"
    return index_url


def fetch_section(url: str, section: str = "risk_factors") -> str:
    res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    soup = BeautifulSoup(res.content, "html.parser")
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n{2,}", "\n", text)
    lower = text.lower()

    start_marker, end_marker = SECTIONS.get(section, (None, None))
    if start_marker:
        start = lower.find(start_marker)
        if start != -1:
            end = lower.find(end_marker, start + 200) if end_marker else -1
            if end != -1:
                return text[start:end]
    return text[:60_000]


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
