import os
from dotenv import load_dotenv

load_dotenv()

SEC_API_KEY = os.getenv("SEC_API_KEY", "")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

if HF_API_TOKEN:
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_API_TOKEN

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.1"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
TOP_K = 5
