from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from config import EMBEDDING_MODEL, LLM_REPO_ID, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a financial analyst. Use only the SEC filing context below to answer precisely.
If the answer is not in the context, say "The filing does not explicitly mention that."

Context:
{context}

Question: {question}
Answer:""",
)


def build_vectorstore(text: str, metadata: dict | None = None):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_text(text)
    metas = [metadata or {}] * len(chunks)
    vectorstore = FAISS.from_texts(chunks, get_embeddings(), metadatas=metas)
    return vectorstore, chunks


def build_retriever(vectorstore, chunks: list[str]) -> EnsembleRetriever:
    dense = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    sparse = BM25Retriever.from_texts(chunks)
    sparse.k = TOP_K
    return EnsembleRetriever(retrievers=[sparse, dense], weights=[0.4, 0.6])


def run_rag(retriever, question: str) -> dict:
    llm = HuggingFaceEndpoint(
        repo_id=LLM_REPO_ID,
        temperature=0.2,
        max_new_tokens=512,
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
    )
    return chain.invoke({"query": question})
