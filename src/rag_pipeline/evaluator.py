"""Ragas-inspired evaluation metrics for RAG pipelines."""

from dataclasses import dataclass
import re
from typing import Sequence

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "with",
}
_WORD_RE = re.compile(r"[a-z0-9]+")


def _content_terms(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS}


@dataclass(frozen=True)
class RagEvaluationReport:
    """Stores the four core Ragas-style RAG evaluation metrics."""

    context_relevancy: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float


class RagEvaluator:
    """Computes deterministic Ragas-style quality scores for retrieved contexts and answers."""

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: Sequence[str],
        ground_truth: str | None = None,
    ) -> RagEvaluationReport:
        query_terms = _content_terms(query)
        answer_terms = _content_terms(answer)
        context_terms = _content_terms(" ".join(contexts))

        context_relevancy = (
            len(query_terms & context_terms) / max(len(query_terms), 1)
        )
        faithfulness = (
            len(answer_terms & context_terms) / max(len(answer_terms), 1)
        )
        answer_relevancy = (
            len(query_terms & answer_terms) / max(len(query_terms), 1)
        )
        if ground_truth:
            gt_terms = _content_terms(ground_truth)
            context_recall = len(gt_terms & context_terms) / max(len(gt_terms), 1)
        else:
            context_recall = context_relevancy

        return RagEvaluationReport(
            context_relevancy=round(context_relevancy, 4),
            context_recall=round(context_recall, 4),
            faithfulness=round(faithfulness, 4),
            answer_relevancy=round(answer_relevancy, 4),
        )
