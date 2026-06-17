
# ------------------
import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"  # Prevent Torch + Streamlit crash on Windows
import streamlit as st
import requests
import re
import csv
import html
import difflib
from bs4 import BeautifulSoup

from sec_api import XbrlApi, QueryApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEndpoint
from langchain.prompts import PromptTemplate

# 🔐 API Keys
# 🔐 API Keys
SEC_API_KEY = os.getenv("SEC_API_KEY", "")
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_API_TOKEN", "")

# cli_sec_chatbot.py
from sec_api import XbrlApi, QueryApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
import requests, re, csv, html, difflib
from bs4 import BeautifulSoup

# Set up APIs
SEC_API_KEY = "your_key"
xbrlApi = XbrlApi(SEC_API_KEY)
queryApi = QueryApi(api_key=SEC_API_KEY)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def load_company_reference():
    reference = {}
    with open("company_reference.csv", newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base = row["name"].split()[0].lower()
            reference[base] = {"cik": row["cik"], "ticker": row["ticker"]}
    return reference

company_reference = load_company_reference()

def clean_text(text):
    text = html.unescape(text)
    try: text = text.encode().decode('unicode_escape')
    except: pass
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\\u\d{4}', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_narrative_html_sections(url):
    res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(res.content, "html.parser")
    text = soup.get_text(separator="\n")
    text = re.sub(r'\n+', '\n', text)
    lower = text.lower()
    start = lower.find("item 1a")
    end = lower.find("item 2")
    if start != -1 and end != -1:
        return text[start:end]
    print("⚠️ Fallback to full document text")
    return text[:40000]

def build_vectorstore_from_url(htm_url):
    html_text = extract_narrative_html_sections(htm_url)
    chunks = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300).split_text(clean_text(html_text))
    print(f"🧱 Chunked into {len(chunks)} sections.")
    return FAISS.from_texts(chunks, embeddings)

def get_cik_from_name(name):
    name = name.lower().strip()
    if name in company_reference:
        return company_reference[name]["cik"]
    for company, info in company_reference.items():
        if name in company:
            return info["cik"]
    match = difflib.get_close_matches(name, company_reference.keys(), n=1)
    if match:
        return company_reference[match[0]]["cik"]
    return None

def get_10k_url(cik, year):
    query = {
        "query": {
            "query_string": {
                "query": f"cik:{int(cik)} AND formType:\"10-K\" AND filedAt:[{year}-01-01 TO {year}-12-31]"
            }
        },
        "from": "0", "size": "1", "sort": [{ "filedAt": { "order": "desc" }}]
    }
    try:
        results = queryApi.get_filings(query)
        filing = results["filings"][0]
        index_url = filing["linkToFilingDetails"]
        res = requests.get(index_url, headers={"User-Agent": "Mozilla/5.0"})
        matches = re.findall(r'href="(.*10-k\.htm)"', res.text, re.IGNORECASE)
        if matches:
            return f"{index_url.rsplit('/', 1)[0]}/{matches[0]}"
        return index_url
    except Exception as e:
        print("❌ Failed to fetch 10-K:", e)
        return None

def ask_question(vectorstore, question):
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a financial analyst assistant. Use the context below to answer the question concisely.
If not found, say: 'The filing does not explicitly mention that.'

Context:
{context}

Question: {question}
Answer:
"""
    )
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.1",
        temperature=0.2,
        max_new_tokens=512
    )
    retriever = vectorstore.as_retriever()
    docs = retriever.get_relevant_documents(question)
    print("🔍 Top retrieved context preview:\n", docs[0].page_content[:500], "...\n")

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template}
    )
    return chain.invoke(question)

# -----------------------------
# 🚀 CLI Execution
# -----------------------------
if __name__ == "__main__":
    query = input("Ask your SEC filing question (e.g. 'What risks did Apple mention in 2023?')\n> ")
    company_match = re.search(r"\b([A-Za-z]+)\b", query)
    year_match = re.search(r"(\d{4})", query)
    if not company_match or not year_match:
        print("❌ Please include a company name and year.")
        exit()

    company, year = company_match.group(1), year_match.group(1)
    cik = get_cik_from_name(company)
    if not cik:
        print(f"❌ Company '{company}' not found in reference CSV.")
        exit()

    filing_url = get_10k_url(cik, year)
    if not filing_url:
        print("❌ Filing not found.")
        exit()

    print(f"📄 10-K found: {filing_url}")
    vectorstore = build_vectorstore_from_url(filing_url)
    answer = ask_question(vectorstore, query)
    print("💬 Answer:", answer)
