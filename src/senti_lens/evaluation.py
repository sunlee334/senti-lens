"""Held-out metrics for queries, extracted opinions, and whole-answer verdicts."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .analyzer import ALGORITHM_VERSION
from .data import LABELS, Evaluation, Example, prepare_examples

if TYPE_CHECKING:
    from .analyzer import Analyzer


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(matched: int, predicted: int, gold: int) -> dict:
    return {
        "matched": matched,
        "predicted": predicted,
        "gold": gold,
        "precision": _ratio(matched, predicted),
        "recall": _ratio(matched, gold),
        "f1": _ratio(2 * matched, predicted + gold),
    }


def _classification(pairs: Counter) -> dict:
    labels = {}
    for label in LABELS:
        gold = sum(n for (expected, _), n in pairs.items() if expected == label)
        predicted = sum(n for (_, actual), n in pairs.items() if actual == label)
        labels[label] = _metrics(pairs[label, label], predicted, gold)
    # The three-way score is comparable across languages only with all three gold classes.
    macro_f1 = None
    if all(row["gold"] for row in labels.values()):
        macro_f1 = sum(row["f1"] for row in labels.values()) / len(LABELS)
    return {"examples": sum(pairs.values()), "macro_f1": macro_f1, "labels": labels}


@dataclass
class _RecordTotals:
    samples: int = 0
    matched: int = 0
    predicted: int = 0
    gold: int = 0

    def add(self, matched: int, predicted: int, gold: int) -> None:
        self.samples += 1
        self.matched += matched
        self.predicted += predicted
        self.gold += gold

    def report(self) -> dict:
        return {"samples": self.samples, **_metrics(self.matched, self.predicted, self.gold)}


@dataclass
class _AnswerScores:
    all_records: _RecordTotals = field(default_factory=_RecordTotals)
    query_only: _RecordTotals = field(default_factory=_RecordTotals)
    factual_samples: int = 0
    factual_false_positives: int = 0

    def add(
        self, gold: Sequence[Evaluation], predicted: Sequence[Evaluation],
        has_query_only_target: bool, factual: bool,
    ) -> None:
        # Counters implement one-to-one matching local to this row, including duplicate output.
        matched = sum((Counter(gold) & Counter(predicted)).values())
        self.all_records.add(matched, len(predicted), len(gold))
        if has_query_only_target:
            self.query_only.add(matched, len(predicted), len(gold))
        if factual:
            self.factual_samples += 1
            self.factual_false_positives += bool(predicted)

    def report(self) -> dict:
        return {
            "all": self.all_records.report(),
            "query_only_target": self.query_only.report(),
            "factual_only": {
                "samples": self.factual_samples,
                "false_positive_answers": self.factual_false_positives,
                "false_positive_rate": _ratio(self.factual_false_positives, self.factual_samples),
            },
        }


class _LanguageScores:
    def __init__(self) -> None:
        self.queries = Counter()
        self.holders = defaultdict(Counter)
        self.answers = _AnswerScores()

    def add_query(self, expected: str, predicted: str, holder: str | None) -> None:
        if predicted not in LABELS:
            raise ValueError(f"Unknown predicted query sentiment {predicted!r}")
        self.queries[expected, predicted] += 1
        if holder is not None:
            self.holders[holder][expected, predicted] += 1

    def report(self) -> dict:
        query = _classification(self.queries)
        query["by_holder"] = {
            holder: _classification(self.holders[holder]) for holder in ("self", "other", "both")
        }
        return {
            "query": query,
            "answer": {"inference": self.answers.report()},
        }


def _union_ranges(ranges: set[tuple[int, int]]) -> list[tuple[int, int]]:
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged.pop()
            merged.append((previous_start, max(end, previous_end)))
        else:
            merged.append((start, end))
    return merged


class _VerdictScores:
    def __init__(self) -> None:
        self.observations = 0
        self.answers = 0
        self.reviewed_answers = 0
        self.pairs = Counter()
        self.statuses = Counter()
        self.gold_statuses = Counter()
        self.reasons = Counter()
        self.long_input_used = 0
        self.evidence = _RecordTotals()
        self.exact_evidence_answers = 0

    def add(self, row: Example, prediction: dict | None) -> None:
        self.observations += 1
        self.answers += row.answer is not None
        if prediction is None:
            return
        gold = row.answer_verdict
        self.reviewed_answers += row.answer is not None
        self.pairs[gold.label, prediction["label"]] += 1
        self.statuses[prediction["status"]] += 1
        self.gold_statuses[gold.status] += 1
        self.reasons[prediction["reason"]] += 1
        self.long_input_used += prediction["long_input_used"]
        if gold.evidence_spans:
            gold_ranges = {(span.start, span.end) for span in gold.evidence_spans}
            predicted_ranges = {(span["start"], span["end"]) for span in prediction.get("evidence_spans", ())}
            self.exact_evidence_answers += gold_ranges == predicted_ranges
            expected = _union_ranges(gold_ranges)
            predicted = _union_ranges(predicted_ranges)
            matched = sum(max(0, min(right, end) - max(left, start))
                          for left, right in expected for start, end in predicted)
            self.evidence.add(matched, sum(end - start for start, end in predicted),
                              sum(end - start for start, end in expected))

    def report(self) -> dict:
        labels = _classification(self.pairs)
        classified = self.statuses["classified"]
        gold_classified = self.gold_statuses["classified"]
        proportions = {}
        for label, counts in labels["labels"].items():
            predicted = _ratio(counts["predicted"], classified)
            gold = _ratio(counts["gold"], gold_classified)
            proportions[label] = {
                "predicted_ratio": predicted, "gold_ratio": gold,
                "difference_pp": 100 * (predicted - gold) if predicted is not None and gold is not None else None,
            }
        flips = {
            "positive_to_negative": self.pairs["positive", "negative"],
            "negative_to_positive": self.pairs["negative", "positive"],
        }
        return {
            "total_observations": self.observations, "total_answers": self.answers,
            "reviewed_observations": labels["examples"], "reviewed_answers": self.reviewed_answers,
            "classified": classified, "gold_classified": gold_classified,
            "labels": labels["labels"], "macro_f1": labels["macro_f1"],
            "polarity_reversals": {**flips, "total": sum(flips.values())},
            "abstention_rate": _ratio(self.statuses["needs_review"], self.reviewed_answers),
            "status_counts": dict(self.statuses), "gold_status_counts": dict(self.gold_statuses),
            "reason_counts": dict(self.reasons), "long_input_used": self.long_input_used,
            "label_proportions": proportions,
            "evidence": {
                "samples": self.evidence.samples, "exact_answers": self.exact_evidence_answers,
                "character_overlap": _metrics(self.evidence.matched, self.evidence.predicted, self.evidence.gold),
            },
        }


def evaluate(analyzer: Analyzer, examples: Iterable[Example], *, long_input: bool = False) -> dict:
    """Score each reviewed observation independently. Annotations are used only for scoring."""
    rows = prepare_examples(examples)
    total = _VerdictScores()
    groups = defaultdict(_VerdictScores)
    by_answer_language = defaultdict(_VerdictScores)
    languages = defaultdict(_LanguageScores)
    failures = defaultdict(lambda: defaultdict(Counter))
    for language in ("en", "ko", "ar", "th"):
        languages[language]
    for row in rows:
        languages[row.query_language]
        if row.answer_language is not None:
            languages[row.answer_language]
        verdict = None
        if row.query_sentiment is not None or row.evaluations is not None or row.answer_verdict is not None:
            answer = row.answer if row.evaluations is not None or row.answer_verdict is not None else None
            result = analyzer._analyze(row.query, answer, long_input=long_input)
            if row.query_sentiment is not None:
                if result.query_sentiment is None:
                    failures[result.failures["query_sentiment"]]["query"][row.query_language] += 1
                else:
                    languages[row.query_language].add_query(row.query_sentiment, result.query_sentiment, row.query_holder)
            if row.evaluations is not None:
                if result.records is None:
                    failures[result.failures["answer_evaluations"]]["answer"][row.answer_language] += 1
                else:
                    languages[row.answer_language].answers.add(
                        row.evaluations, result.records, row.query_only_target is True, row.answer_kind == "factual_only",
                    )
            if row.answer_verdict is not None:
                verdict = result.verdict
        for scores in (total, groups[row.group_id], by_answer_language[row.answer_language or row.query_language]):
            scores.add(row, verdict)

    group_reports = {group: scores.report() for group, scores in sorted(groups.items())}
    differences = [abs(ratio["difference_pp"]) for group in group_reports.values()
                   for ratio in group["label_proportions"].values() if ratio["difference_pp"] is not None]
    report = {
        "languages": {lang: scores.report() for lang, scores in languages.items()},
        "answer_verdict": {
            "supported": True, "model_version": ALGORITHM_VERSION, **total.report(),
            "group_mae_pp": _ratio(sum(differences), len(differences)),
            "groups_with_ratios": len(differences) // len(LABELS),
            "groups": group_reports,
            "languages": {lang: scores.report() for lang, scores in sorted(by_answer_language.items())},
        },
    }
    for reason, counts in failures.items():
        key = {"input_too_long": "length_failures", "out_of_memory": "memory_failures"}[reason]
        report[key] = {task: dict(by_language) for task, by_language in counts.items()}
    return report
