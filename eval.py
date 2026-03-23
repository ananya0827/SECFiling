#!/usr/bin/env python3
"""
Lightweight evaluation for the SEC filing RAG pipeline.

Checks:
  1) Company -> CIK resolution (resolve_company_to_cik)
  2) 10-K URL discovery (get_10k_url) via periodOfReport
  3) Retrieval: whether top-k chunks contain expected keywords (keyword hit rate)

Optional:
  --with-llm   Run one end-to-end ask_question (uses Hugging Face Inference; costs API quota)

Usage:
  python eval.py
  python eval.py --cases path/to/cases.json
  python eval.py --skip-retrieval
  python eval.py --with-llm
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("STREAMLIT_WATCHER_TYPE", "none")

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")


def _norm_cik(s: str) -> str:
    return str(int(str(s).strip()))


def _load_cases(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_resolve(cases: dict) -> tuple[int, int]:
    from sec_chatbot import resolve_company_to_cik

    ok, total = 0, 0
    print("\n--- Company resolution ---")
    for row in cases.get("resolve", []):
        total += 1
        inp = row["input"]
        want = _norm_cik(row["expect_cik"])
        cik, label = resolve_company_to_cik(inp)
        got = _norm_cik(cik) if cik else None
        pass_ = got == want
        ok += int(pass_)
        status = "PASS" if pass_ else "FAIL"
        print(f"  [{status}] {inp!r} -> {cik} ({label})  (expect CIK {want})")
        if row.get("note"):
            print(f"        note: {row['note']}")
    return ok, total


def run_filing_url(cases: dict) -> tuple[int, int]:
    from sec_chatbot import get_10k_url

    spec = cases.get("filing")
    if not spec:
        return 0, 0
    print("\n--- 10-K URL (periodOfReport) ---")
    cik = spec["cik"]
    year = str(spec["year"])
    subs = spec.get("url_substrings", [])
    url = get_10k_url(cik, year)
    if not url:
        print(f"  [FAIL] Filing not submitted yet (no URL) for CIK {cik} year {year}")
        return 0, 1
    missing = [s for s in subs if s.lower() not in url.lower()]
    ok = not missing
    print(f"  [{'PASS' if ok else 'FAIL'}] {url}")
    if missing:
        print(f"        missing substrings: {missing}")
    return int(ok), 1


def run_retrieval(cases: dict) -> tuple[int, int]:
    from sec_chatbot import build_vectorstore_from_url, get_10k_url

    spec = cases.get("retrieval")
    if not spec:
        return 0, 0
    cik = spec["cik"]
    year = str(spec["year"])
    print("\n--- Retrieval (keyword overlap in top-k chunks) ---")
    url = get_10k_url(cik, year)
    if not url:
        print(f"  [FAIL] Filing not submitted yet (no URL) for CIK {cik} {year}")
        return 0, 1
    print(f"  Filing URL: {url}")
    print("  Building vector store (download + embed)…")
    vs = build_vectorstore_from_url(url)

    ok_q, total_q = 0, 0
    for q in spec.get("questions", []):
        total_q += 1
        question = q["question"]
        keywords = [k.lower() for k in q["keywords"]]
        k = int(q.get("k", 4))
        min_hits = int(q.get("min_hits", 1))
        docs = vs.similarity_search(question, k=k)
        blob = " ".join(d.page_content.lower() for d in docs)
        hits = sum(1 for kw in keywords if kw in blob)
        pass_ = hits >= min_hits
        ok_q += int(pass_)
        status = "PASS" if pass_ else "FAIL"
        print(f"  [{status}] {q.get('id', '?')}: {question[:70]}…")
        print(f"        keywords matched: {hits}/{len(keywords)} (need >= {min_hits}) {keywords}")
    return ok_q, total_q


def run_llm_smoke(cases: dict) -> tuple[int, int]:
    from sec_chatbot import ask_question, build_vectorstore_from_url, get_10k_url

    spec = cases.get("retrieval")
    if not spec or not spec.get("questions"):
        return 0, 0
    cik = spec["cik"]
    year = str(spec["year"])
    q0 = spec["questions"][0]["question"]
    print("\n--- LLM smoke (single question) ---")
    url = get_10k_url(cik, year)
    if not url:
        print("  [FAIL] Filing not submitted yet (no URL)")
        return 0, 1
    vs = build_vectorstore_from_url(url)
    try:
        ans = ask_question(vs, q0)
        ok = bool(ans and len(ans.strip()) > 20)
        print(f"  [{'PASS' if ok else 'FAIL'}] Answer length {len(ans or '')} chars")
        print(f"  Preview: {(ans or '')[:400]}…")
        return int(ok), 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        return 0, 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SEC filing RAG components.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=_ROOT / "eval_cases.json",
        help="Path to eval_cases.json",
    )
    parser.add_argument(
        "--skip-retrieval",
        action="store_true",
        help="Skip download/embed retrieval tests (faster; still runs URL check)",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also run one ask_question via Hugging Face (uses HF token)",
    )
    args = parser.parse_args()

    if not args.cases.exists():
        print(f"Cases file not found: {args.cases}", file=sys.stderr)
        sys.exit(1)

    cases = _load_cases(args.cases)

    if not os.environ.get("SEC_API_KEY"):
        print(
            "Warning: SEC_API_KEY not set; copy .env.example to .env and add your key.\n"
        )

    total_ok = total_n = 0

    o, n = run_resolve(cases)
    total_ok += o
    total_n += n

    o, n = run_filing_url(cases)
    total_ok += o
    total_n += n

    if not args.skip_retrieval:
        o, n = run_retrieval(cases)
        total_ok += o
        total_n += n
    else:
        print("\n--- Retrieval ---\n  (skipped)")

    if args.with_llm:
        if not os.environ.get("HUGGINGFACEHUB_API_TOKEN"):
            print("\n--with-llm requested but HUGGINGFACEHUB_API_TOKEN not set; skipping LLM smoke.")
        else:
            o, n = run_llm_smoke(cases)
            total_ok += o
            total_n += n

    print("\n=== Summary ===")
    if total_n:
        pct = 100.0 * total_ok / total_n
        print(f"Passed {total_ok} / {total_n} checks ({pct:.1f}%)")
    else:
        print("No checks run.")
    if total_ok < total_n:
        sys.exit(1)


if __name__ == "__main__":
    main()
