"""Lightweight semantic TF-IDF retriever and reranker for local/CI execution."""

from collections import Counter
import math
import re
from typing import Sequence

from .chunker import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class MultiVectorRetriever:
    """Indexes document chunks and supports cosine-similarity retrieval + reranking."""

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []

    def index(self, chunks: Sequence[DocumentChunk]) -> None:
        """Build TF-IDF representations over chunk text and metadata."""
        self._chunks = list(chunks)
        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []

        for chunk in self._chunks:
            combined = f"{chunk.doc_type} {chunk.metadata.get('patient_cohort', '')} {chunk.text}"
            tokens = _tokenize(combined)
            tokenized_docs.append(tokens)
            doc_freq.update(set(tokens))

        total_docs = max(len(self._chunks), 1)
        self._idf = {
            term: math.log((1 + total_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self._vectors = [self._to_tfidf(tokens) for tokens in tokenized_docs]

    def _to_tfidf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {
            term: (count / total) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }

    @staticmethod
    def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        """Retrieve top_k chunks ranked by cosine similarity and exact-term overlap."""
        query_tokens = _tokenize(query)
        query_vec = self._to_tfidf(query_tokens)
        query_set = set(query_tokens)

        scored: list[tuple[DocumentChunk, float]] = []
        for chunk, doc_vec in zip(self._chunks, self._vectors):
            base_score = self._cosine(query_vec, doc_vec)
            chunk_terms = set(_tokenize(chunk.text))
            overlap_bonus = 0.15 * (len(query_set & chunk_terms) / max(len(query_set), 1))
            scored.append((chunk, round(base_score + overlap_bonus, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
