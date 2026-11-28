"""Section-aware and large-context overlapping chunker for clinical documents."""

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a chunked segment of a clinical or tabular medical document."""

    chunk_id: str
    doc_id: str
    doc_type: str
    text: str
    metadata: dict[str, str]


class LargeContextChunker:
    """Splits medical documents into overlapping word-window chunks."""

    def __init__(self, chunk_size: int = 45, overlap: int = 10) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, documents: Iterable[dict[str, str]]) -> list[DocumentChunk]:
        """Convert raw document records into overlapping DocumentChunk instances."""
        chunks: list[DocumentChunk] = []
        step = self.chunk_size - self.overlap

        for doc in documents:
            words = doc["content"].split()
            if not words:
                continue
            for idx, start in enumerate(range(0, len(words), step)):
                window = words[start : start + self.chunk_size]
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc['doc_id']}#c{idx}",
                        doc_id=doc["doc_id"],
                        doc_type=doc.get("doc_type", "unknown"),
                        text=" ".join(window),
                        metadata={"patient_cohort": doc.get("patient_cohort", "general")},
                    )
                )
                if start + self.chunk_size >= len(words):
                    break
        return chunks
