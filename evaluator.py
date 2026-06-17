import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rag import get_embeddings


class Timer:
    def __init__(self):
        self._steps: dict[str, dict] = {}

    def start(self, step: str):
        self._steps[step] = {"start": time.perf_counter()}

    def stop(self, step: str) -> float:
        elapsed = time.perf_counter() - self._steps[step]["start"]
        self._steps[step]["elapsed"] = round(elapsed, 2)
        return elapsed

    def report(self) -> dict[str, float]:
        return {s: v["elapsed"] for s, v in self._steps.items() if "elapsed" in v}


def score_retrieval(query: str, source_docs: list) -> list[dict]:
    emb = get_embeddings()
    q_vec = emb.embed_query(query)
    results = []
    for doc in source_docs:
        d_vec = emb.embed_query(doc.page_content)
        sim = float(cosine_similarity([q_vec], [d_vec])[0][0])
        results.append({"text": doc.page_content[:300], "score": round(sim, 3)})
    return sorted(results, key=lambda x: x["score"], reverse=True)


def score_correctness(answer: str, ground_truth: str) -> float:
    emb = get_embeddings()
    a_vec = emb.embed_query(answer)
    g_vec = emb.embed_query(ground_truth)
    return round(float(cosine_similarity([a_vec], [g_vec])[0][0]), 3)


def mean_retrieval_score(scored_chunks: list[dict]) -> float:
    if not scored_chunks:
        return 0.0
    return round(np.mean([c["score"] for c in scored_chunks]), 3)


def hit_rate(scored_chunks: list[dict], threshold: float = 0.4) -> float:
    """Fraction of retrieved chunks above relevance threshold."""
    if not scored_chunks:
        return 0.0
    hits = sum(1 for c in scored_chunks if c["score"] >= threshold)
    return round(hits / len(scored_chunks), 3)


def answer_word_count(answer: str) -> int:
    return len(answer.split())


def context_density(scored_chunks: list[dict]) -> float:
    """Ratio of max score to mean score — higher means one chunk dominated (focused retrieval)."""
    if not scored_chunks:
        return 0.0
    scores = [c["score"] for c in scored_chunks]
    if np.mean(scores) == 0:
        return 0.0
    return round(float(max(scores) / np.mean(scores)), 2)
