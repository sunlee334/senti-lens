"""Stateless analysis of one question and its optional answer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .data import Evaluation, normalize_inputs
from .rules import interpret, query_sentiment

ALGORITHM_VERSION = "sentilens-rules-v2"
DEFAULT_MAX_CHARS = 384


@dataclass
class _Analysis:
    query_sentiment: str | None
    records: list[Evaluation] | None
    verdict: dict
    failures: dict[str, str]


def _render(record: Evaluation, query: str, answer: str, include_spans: bool) -> dict:
    fields = {"target": record.target, "aspect": record.aspect, "evidence": record.evidence}
    item = {"sentiment": record.sentiment}
    for name, span in fields.items():
        text = query if span is not None and span.source == "query" else answer
        item[name] = text[span.start : span.end] if span is not None else None
    if include_spans:
        item["spans"] = {name: asdict(span) if span is not None else None for name, span in fields.items()}
    return item


class Analyzer:
    """Apply fixed linguistic rules. Instances hold only the short-input limit."""

    verdict_model_version = ALGORITHM_VERSION

    def __init__(self, *, max_chars: int = DEFAULT_MAX_CHARS):
        if type(max_chars) is not int or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        self.max_chars = max_chars

    @classmethod
    def load(cls, path: str | Path) -> Analyzer:
        """Signal the 0.1 checkpoint migration before opening the supplied path."""
        raise ValueError(
            "SentiLens 0.2 uses Analyzer() without a checkpoint. "
            "To run a 0.1 checkpoint, use the 0.1 implementation."
        )

    def _answer(
        self, query: str, answer: str | None, long_input: bool
    ) -> tuple[list[Evaluation] | None, dict]:
        size = len(query) + len(answer or "")
        verdict = {
            "status": "unavailable",
            "label": None,
            "reason": "missing_answer",
            "model_version": ALGORITHM_VERSION,
            "evidence_spans": [],
            "input_chars": size,
            "max_chars": self.max_chars,
            "long_input_used": False,
        }
        if answer is None:
            return None, verdict
        if size > self.max_chars and not long_input:
            return None, {**verdict, "status": "failed", "reason": "input_too_long"}
        verdict["long_input_used"] = size > self.max_chars
        try:
            records, decision = interpret(query, answer)
            evidence = [{**asdict(span), "text": answer[span.start : span.end]} for span in decision.spans]
        except MemoryError:
            return None, {**verdict, "status": "failed", "reason": "out_of_memory"}
        return records, {
            **verdict,
            "status": "classified" if decision.label is not None else "needs_review",
            "reason": decision.reason,
            "label": decision.label,
            "evidence_spans": evidence,
        }

    def predict_answer_verdict(
        self, query: str, answer: str | None = None, *, long_input: bool = False
    ) -> dict:
        """Return one verdict with evidence offsets into the original answer."""
        query, answer = normalize_inputs(query, answer)
        return self._answer(query, answer, long_input)[1]

    def _analyze(self, query: str, answer: str | None, *, long_input: bool) -> _Analysis:
        query, answer = normalize_inputs(query, answer)
        records, verdict = self._answer(query, answer, long_input)
        failures = {}
        sentiment = None
        if len(query) <= self.max_chars or long_input:
            try:
                sentiment = query_sentiment(query)
            except MemoryError:
                failures["query_sentiment"] = "out_of_memory"
        else:
            failures["query_sentiment"] = "input_too_long"
        if verdict["status"] == "failed":
            failures["answer_evaluations"] = verdict["reason"]
        return _Analysis(sentiment, records, verdict, failures)

    @staticmethod
    def _require_complete(result: _Analysis) -> None:
        if "input_too_long" in result.failures.values():
            raise ValueError("Input exceeds max_chars. Set long_input=True to process the complete text.")
        if result.failures:
            raise MemoryError("Insufficient memory to analyze the complete text.")

    def predict_records(
        self, query: str, answer: str | None = None, *, long_input: bool = False
    ) -> tuple[str, list[Evaluation] | None]:
        """Return the query label and typed, source-local opinion records."""
        result = self._analyze(query, answer, long_input=long_input)
        self._require_complete(result)
        assert result.query_sentiment is not None
        return result.query_sentiment, result.records

    def analyze(
        self,
        query: str,
        answer: str | None = None,
        *,
        include_spans: bool = False,
        long_input: bool = False,
        include_answer_verdict: bool = False,
    ) -> dict:
        """Analyze the current pair. Request include_answer_verdict for the overall decision."""
        result = self._analyze(query, answer, long_input=long_input)
        if not include_answer_verdict:
            self._require_complete(result)
        output = {
            "query_sentiment": result.query_sentiment,
            "answer_evaluations": None
            if result.records is None
            else [_render(record, query, answer or "", include_spans) for record in result.records],
        }
        if include_answer_verdict:
            output["answer_verdict"] = result.verdict
            if result.failures:
                output["analysis_failures"] = result.failures
        return output
