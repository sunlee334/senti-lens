"""Held-out metrics for queries, extracted opinions, and whole-answer verdicts."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .data import LABELS, Evaluation, Example, Span, check_split_overlap, prepare_examples
from .model import SPAN_ROLES, RoleProposals, is_allocation_failure

if TYPE_CHECKING:
    from .analyzer import Analyzer


def _ratio(numerator: int, denominator: int) -> float | None:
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


def select_verdict_threshold(scores: list[tuple[str | None, str, float]]) -> float:
    """Select the lowest threshold with the best validation Macro F1."""
    def score(threshold: float) -> float:
        pairs = Counter((gold, label if label in LABELS and confidence >= threshold else None)
                        for gold, label, confidence in scores)
        return _classification(pairs)["macro_f1"]

    return max((step / 20 for step in range(10, 20)), key=score)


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


@dataclass
class _ProposalRecall:
    gold: int = 0
    top_k_matched: int = 0
    accepted_matched: int = 0

    def add(self, expected: set[Span], proposals: RoleProposals) -> None:
        self.gold += len(expected)
        self.top_k_matched += len(expected.intersection(proposals.top_k))
        self.accepted_matched += len(expected.intersection(proposals.accepted))

    def report(self) -> dict:
        return {
            "gold": self.gold,
            "top_k_matched": self.top_k_matched,
            "accepted_matched": self.accepted_matched,
            "top_k_recall": _ratio(self.top_k_matched, self.gold),
            "accepted_recall": _ratio(self.accepted_matched, self.gold),
        }


class _LanguageScores:
    def __init__(self) -> None:
        self.queries = Counter()
        self.holders = defaultdict(Counter)
        self.answers = {
            mode: _AnswerScores()
            for mode in ("inference", "gold_evidence", "gold_evidence_forced", "gold_links")
        }
        self.proposals = {role: _ProposalRecall() for role in SPAN_ROLES}

    def add_query(self, expected: str, predicted: str, holder: str | None) -> None:
        if predicted not in LABELS:
            raise ValueError(f"Unknown predicted query sentiment {predicted!r}")
        self.queries[expected, predicted] += 1
        if holder is not None:
            self.holders[holder][expected, predicted] += 1

    def report(self, answer_trained: bool) -> dict:
        query = _classification(self.queries)
        query["by_holder"] = {
            holder: _classification(self.holders[holder]) for holder in ("self", "other", "both")
        }
        return {
            "query": query,
            "answer": {k: v.report() for k, v in self.answers.items()} if answer_trained else None,
            "proposal_recall": (
                {role: scores.report() for role, scores in self.proposals.items()}
                if answer_trained else None
            ),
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


def _evaluate_verdicts(analyzer: Analyzer, rows: list[Example], long_input: bool) -> dict:
    total = _VerdictScores()
    groups = defaultdict(_VerdictScores)
    languages = defaultdict(_VerdictScores)
    for row in rows:
        prediction = None
        if row.answer_verdict is not None:
            prediction = analyzer.predict_answer_verdict(row.query, row.answer, long_input=long_input)
        for scores in (total, groups[row.group_id], languages[row.answer_language or row.query_language]):
            scores.add(row, prediction)
    return {
        "supported": analyzer.verdict_model_version is not None,
        "model_version": analyzer.verdict_model_version,
        "confidence_threshold": analyzer.verdict_threshold,
        **total.report(),
        "languages": {language: scores.report() for language, scores in sorted(languages.items())},
        "groups": {group: scores.report() for group, scores in sorted(groups.items())},
    }


def _position(span: Span | None) -> tuple:
    return (span.source, span.start, span.end) if span else ("", -1, -1)


def _try_evaluation(call, isolate_memory_failure: bool, *args, **options):
    try:
        return call(*args, **options)
    except (MemoryError, RuntimeError) as error:
        if not isolate_memory_failure or not is_allocation_failure(error):
            raise
        return None


def _answer_outputs(analyzer: Analyzer, query: str, answer: str, gold: tuple[Evaluation, ...],
                    normal: list[Evaluation], **options) -> tuple[dict, dict]:
    evidence = tuple(sorted({record.evidence for record in gold}, key=_position))
    links = tuple(sorted(
        {(r.target, r.aspect, r.evidence) for r in gold},
        key=lambda link: tuple(_position(span) for span in link),
    ))
    proposals = analyzer.proposal_spans(query, answer, **options) if gold else {}
    outputs = {"inference": normal}
    for mode, hints in (
        ("gold_evidence", {"gold_evidence": evidence}),
        ("gold_evidence_forced", {"gold_evidence_forced": evidence}),
        ("gold_links", {"gold_evidence": evidence, "gold_links": links}),
    ):
        _, predictions = analyzer.predict_records(query, answer, **hints, **options)
        if predictions is None:
            raise ValueError(f"Missing extraction result for diagnostic {mode}")
        outputs[mode] = predictions
    return proposals, outputs


def evaluate(analyzer: Analyzer, examples: Iterable[Example], *, long_input: bool = False) -> dict:
    """Score held-out reviewed labels per language and explicitly annotated row slices.

    'gold_evidence' fixes anchor positions with the normal link threshold. The
    'gold_evidence_forced' diagnostic requires at least one link per supplied anchor.
    'gold_links' fixes complete links. All conditions predict polarity independently.
    Proposal recall counts unique, non-null gold spans within each role and example.
    Query-only checkpoints report None for answer metrics. Undefined rates are None.
    """
    options = {"long_input": True} if long_input else {}
    rows = prepare_examples(examples)
    check_split_overlap(rows, analyzer.training_groups, getattr(analyzer, "training_query_fingerprints", ()),
                        split="Evaluation", reference="training")
    check_split_overlap(rows, getattr(analyzer, "verdict_validation_groups", ()),
                        getattr(analyzer, "verdict_validation_query_fingerprints", ()),
                        split="Evaluation", reference="verdict calibration")

    verdict_reviews = any(row.answer_verdict is not None for row in rows)
    length_limit = analyzer.max_chars if verdict_reviews and not long_input else None
    length_failures = {"query": Counter(), "answer": Counter()}
    memory_failures = {"query": Counter(), "answer": Counter()}
    languages = defaultdict(_LanguageScores)
    for language in ("en", "ko", "ar", "th"):
        languages[language]
    for row in rows:
        query_scores = languages[row.query_language]
        if row.answer_language:
            languages[row.answer_language]
        score_answer = analyzer.answer_trained and row.evaluations is not None
        score_query = getattr(analyzer, "query_trained", True) and row.query_sentiment is not None
        if length_limit is not None:
            if score_query and len(row.query) > length_limit:
                length_failures["query"][row.query_language] += 1
                score_query = False
            if score_answer and len(row.query) + len(row.answer) > length_limit:
                length_failures["answer"][row.answer_language] += 1
                score_answer = False
        if not score_query and not score_answer:
            continue
        query, answer = row.query, row.answer if score_answer else None
        prediction = _try_evaluation(analyzer.predict_records, verdict_reviews, query, answer, **options)
        if prediction is None and score_answer:
            memory_failures["answer"][row.answer_language] += 1
            score_answer = False
            if score_query:
                prediction = _try_evaluation(analyzer.predict_records, True, query, None, **options)
        if prediction is None:
            if score_query:
                memory_failures["query"][row.query_language] += 1
            continue
        query_prediction, normal = prediction
        if score_query:
            query_scores.add_query(row.query_sentiment, query_prediction, row.query_holder)
        if not score_answer:
            continue
        if normal is None:
            raise ValueError("Missing extraction result for reviewed answer")
        gold = row.evaluations
        result = _try_evaluation(_answer_outputs, verdict_reviews, analyzer, query, answer, gold, normal, **options)
        if result is None:
            memory_failures["answer"][row.answer_language] += 1
            continue
        proposals, outputs = result
        language = languages[row.answer_language]
        for role, proposed in proposals.items():
            expected = {getattr(record, role) for record in gold} - {None}
            language.proposals[role].add(expected, proposed)
        for mode, predictions in outputs.items():
            language.answers[mode].add(
                gold, predictions, row.query_only_target is True, row.answer_kind == "factual_only"
            )

    report = {
        "languages": {lang: scores.report(analyzer.answer_trained) for lang, scores in languages.items()}
    }
    if any(length_failures.values()):
        report["length_failures"] = {task: dict(counts) for task, counts in length_failures.items()}
    if any(memory_failures.values()):
        report["memory_failures"] = {task: dict(counts) for task, counts in memory_failures.items()}
    if getattr(analyzer, "verdict_model_version", None) is not None or verdict_reviews:
        report["answer_verdict"] = _evaluate_verdicts(analyzer, rows, long_input)
    return report
