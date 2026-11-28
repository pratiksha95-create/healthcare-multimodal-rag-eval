"""End-to-end Healthcare RAG orchestration."""

from dataclasses import dataclass
from typing import Iterable

from .chunker import DocumentChunk, LargeContextChunker
from .evaluator import RagEvaluationReport, RagEvaluator
from .retriever import MultiVectorRetriever


@dataclass(frozen=True)
class RagResponse:
    """Structured RAG response with citations and evaluation metrics."""

    query: str
    answer: str
    retrieved_chunks: list[tuple[DocumentChunk, float]]
    evaluation: RagEvaluationReport


class HealthcareRagPipeline:
    """Coordinates chunking, retrieval, grounded synthesis, and Ragas-style evaluation."""

    def __init__(self, chunk_size: int = 45, overlap: int = 10) -> None:
        self.chunker = LargeContextChunker(chunk_size=chunk_size, overlap=overlap)
        self.retriever = MultiVectorRetriever()
        self.evaluator = RagEvaluator()

    def ingest(self, documents: Iterable[dict[str, str]]) -> int:
        """Chunk and index medical documents, returning the number of indexed chunks."""
        chunks = self.chunker.chunk_documents(documents)
        self.retriever.index(chunks)
        return len(chunks)

    def ask(
        self,
        query: str,
        top_k: int = 2,
        ground_truth: str | None = None,
    ) -> RagResponse:
        """Retrieve relevant context, synthesize a grounded answer, and evaluate."""
        results = self.retriever.retrieve(query, top_k=top_k)
        contexts = [chunk.text for chunk, _ in results]

        if results:
            top_chunk, _ = results[0]
            answer = f"[{top_chunk.doc_id}] {top_chunk.text}"
        else:
            answer = "No relevant clinical records found."

        report = self.evaluator.evaluate(
            query=query,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
        )
        return RagResponse(
            query=query,
            answer=answer,
            retrieved_chunks=results,
            evaluation=report,
        )
