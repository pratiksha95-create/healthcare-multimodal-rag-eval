"""Unit tests for the Healthcare Multimodal RAG & Evaluation pipeline."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_pipeline import HealthcareRagPipeline


SAMPLE_DOCS = [
    {
        "doc_id": "DOC-1",
        "doc_type": "lab_report",
        "patient_cohort": "Endocrinology",
        "content": "HbA1c is 7.4 percent and fasting glucose is 142 mg/dL.",
    },
    {
        "doc_id": "DOC-2",
        "doc_type": "discharge_summary",
        "patient_cohort": "Cardiology",
        "content": "Discharged on furosemide 20 mg daily with cardiology follow-up in 14 days.",
    },
]


class TestHealthcareRagPipeline(unittest.TestCase):
    def test_ingest_and_retrieve_relevant_document(self) -> None:
        pipeline = HealthcareRagPipeline(chunk_size=20, overlap=5)
        count = pipeline.ingest(SAMPLE_DOCS)
        self.assertGreaterEqual(count, 2)

        response = pipeline.ask(
            "What is the HbA1c and fasting glucose?",
            top_k=1,
            ground_truth="HbA1c 7.4 percent fasting glucose 142",
        )
        self.assertIn("DOC-1", response.answer)
        self.assertGreaterEqual(response.evaluation.faithfulness, 0.8)
        self.assertGreater(response.evaluation.context_recall, 0.5)

    def test_empty_corpus_handles_gracefully(self) -> None:
        pipeline = HealthcareRagPipeline()
        count = pipeline.ingest([])
        self.assertEqual(count, 0)
        response = pipeline.ask("Any labs?")
        self.assertEqual(response.answer, "No relevant clinical records found.")


if __name__ == "__main__":
    unittest.main()
