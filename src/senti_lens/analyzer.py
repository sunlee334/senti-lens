"""Stateless analysis of one question and its optional answer."""

from __future__ import annotations

from dataclasses import asdict

from .data import normalize_inputs
from .rules import interpret

ALGORITHM_VERSION = "sentilens-rules-v9"
DEFAULT_MAX_CHARS = 4096


class Analyzer:
    """Apply fixed linguistic rules. Instances hold only the short-input limit."""

    def __init__(self, *, max_chars: int = DEFAULT_MAX_CHARS):
        if type(max_chars) is not int or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        self.max_chars = max_chars

    def predict_answer_verdict(
        self, query: str, answer: str | None = None, *, long_input: bool = False
    ) -> dict:
        """Return one verdict with evidence offsets into the original answer."""
        query, answer = normalize_inputs(query, answer)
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
            return verdict
        if size > self.max_chars and not long_input:
            return {**verdict, "status": "failed", "reason": "input_too_long"}
        verdict["long_input_used"] = size > self.max_chars
        try:
            decision = interpret(query, answer)
            evidence = [{**asdict(span), "text": answer[span.start : span.end]} for span in decision.spans]
        except MemoryError:
            return {**verdict, "status": "failed", "reason": "out_of_memory"}
        return {
            **verdict,
            "status": "classified" if decision.label is not None else "needs_review",
            "reason": decision.reason,
            "label": decision.label,
            "evidence_spans": evidence,
        }

    def analyze(self, query: str, answer: str | None = None, *, long_input: bool = False) -> dict:
        """Classify the reply. The question supplies context for its subject and intended use."""
        return {"answer_verdict": self.predict_answer_verdict(query, answer, long_input=long_input)}
