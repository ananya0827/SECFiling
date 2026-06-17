from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from huggingface_hub import InferenceClient
from pydantic import Field
from typing import List

from config import EMBEDDING_MODEL, LLM_REPO_ID, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, HF_API_TOKEN

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


SYSTEM_PROMPT = (
    "You are a financial analyst assistant. "
    "Answer questions using only the SEC filing context provided. "
    "If the answer is not in the context, say 'The filing does not explicitly mention that.'"
)


class HybridRetriever(BaseRetriever):
    """Combines BM25 and FAISS via reciprocal rank fusion."""
    dense_retriever: object = Field(exclude=True)
    sparse_retriever: object = Field(exclude=True)
    k: int = TOP_K

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str) -> List[Document]:
        dense_docs  = self.dense_retriever.invoke(query)
        sparse_docs = self.sparse_retriever.invoke(query)

        scores: dict[str, float] = {}
        seen:   dict[str, Document] = {}

        for rank, doc in enumerate(dense_docs):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 0.6 / (rank + 1)
            seen[key] = doc

        for rank, doc in enumerate(sparse_docs):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 0.4 / (rank + 1)
            seen[key] = doc

        ranked = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        return [seen[k] for k in ranked[: self.k]]


def build_vectorstore(text: str, metadata: dict | None = None):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_text(text)
    metas = [metadata or {}] * len(chunks)
    vectorstore = FAISS.from_texts(chunks, get_embeddings(), metadatas=metas)
    return vectorstore, chunks


def build_retriever(vectorstore, chunks: list[str]) -> HybridRetriever:
    dense  = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    sparse = BM25Retriever.from_texts(chunks)
    sparse.k = TOP_K
    return HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)


def run_rag(retriever: HybridRetriever, question: str) -> dict:
    source_docs = retriever.invoke(question)
    context     = "\n\n".join(d.page_content for d in source_docs)

    user_message = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

    client = InferenceClient(model=LLM_REPO_ID, token=HF_API_TOKEN)
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=512,
        temperature=0.2,
    )
    answer = response.choices[0].message.content.strip()
    return {"result": answer, "source_documents": source_docs}
