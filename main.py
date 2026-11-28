"""CLI entry point for the Healthcare Multimodal RAG & Evaluation demo."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import HealthcareRagPipeline


def main() -> None:
    data_path = Path(__file__).parent / "data" / "sample_clinical_notes.json"
    documents = json.loads(data_path.read_text(encoding="utf-8"))

    pipeline = HealthcareRagPipeline(chunk_size=45, overlap=10)
    chunk_count = pipeline.ingest(documents)
    print(f"Indexed {chunk_count} clinical chunks from {len(documents)} documents.\n")

    queries = [
        (
            "What was the patient's HbA1c and fasting glucose?",
            "Fasting plasma glucose 142 mg/dL and HbA1c 7.4%",
        ),
        (
            "What cardiology discharge medications and follow-up were prescribed?",
            "furosemide 20 mg daily and cardiology follow-up in 14 days",
        ),
    ]

    for query, gt in queries:
        response = pipeline.ask(query, top_k=2, ground_truth=gt)
        print(f"Query: {response.query}")
        print(f"Answer: {response.answer}")
        print(f"Evaluation: {response.evaluation}\n")


if __name__ == "__main__":
    main()
