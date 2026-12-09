"""Held-out query classification and exact-position answer extraction metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .data import LABELS, Evaluation, Example, Span, prepare_examples
from .model import SPAN_ROLES, RoleProposals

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


def _position(span: Span | None) -> tuple:
    return (span.source, span.start, span.end) if span else ("", -1, -1)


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
    overlap = {row.group_id for row in rows}.intersection(analyzer.training_groups)
    if overlap:
        raise ValueError(f"Evaluation groups also appear in training: {sorted(overlap)}")

    languages = defaultdict(_LanguageScores)
    for language in ("en", "ko", "ar", "th"):
        languages[language]
    for row in rows:
        query_scores = languages[row.query_language]
        if row.answer_language:
            languages[row.answer_language]
        score_answer = analyzer.answer_trained and row.evaluations is not None
        if row.query_sentiment is None and not score_answer:
            continue
        query, answer = row.query, row.answer if score_answer else None
        query_prediction, normal = analyzer.predict_records(query, answer, **options)
        if row.query_sentiment is not None:
            query_scores.add_query(row.query_sentiment, query_prediction, row.query_holder)
        if not score_answer:
            continue
        if normal is None:
            raise ValueError("Missing extraction result for reviewed answer")
        gold = row.evaluations
        evidence = tuple(sorted({record.evidence for record in gold}, key=_position))
        links = tuple(sorted(
            {(r.target, r.aspect, r.evidence) for r in gold},
            key=lambda link: tuple(_position(span) for span in link),
        ))
        language = languages[row.answer_language]
        if gold:
            proposals = analyzer.proposal_spans(query, answer, **options)
            for role in SPAN_ROLES:
                expected = {getattr(record, role) for record in gold} - {None}
                language.proposals[role].add(expected, proposals[role])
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
        for mode, predictions in outputs.items():
            language.answers[mode].add(
                gold, predictions, row.query_only_target is True, row.answer_kind == "factual_only"
            )

    return {
        "languages": {lang: scores.report(analyzer.answer_trained) for lang, scores in languages.items()}
    }
