"""Local training, checkpoint IO and independent query/answer inference."""

from __future__ import annotations

import hashlib
import io
import math
import os
import pickle
import random
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path

import torch

from .data import (LABELS, VERDICT_LABELS, Evaluation, Example, Span, check_split_overlap, normalize_inputs,
                   prepare_examples, query_fingerprint, validate_span)
from .evaluation import select_verdict_threshold
from .model import Link, Network, RoleProposals, hangul_jamo_ids, is_allocation_failure
from .verdict import LEGACY_MODEL_FAMILY, MODEL_FAMILY, POSITION_MODEL_FAMILY, select_evidence, verdict_inputs


def _check_length(query: str, answer: str | None, limit: int) -> None:
    length = len(query) + len(answer or "")
    if length > limit:
        raise ValueError(f"Input has {length} characters; checkpoint limit is {limit}.")


def _validate_diagnostics(
    query: str, answer: str | None, gold_evidence: tuple[Span, ...] | None,
    gold_evidence_forced: tuple[Span, ...] | None, gold_links: tuple[Link, ...] | None,
) -> None:
    if gold_evidence is None and gold_evidence_forced is None and gold_links is None:
        return
    if answer is None:
        raise ValueError("Diagnostic spans require a nonblank answer")
    if gold_evidence_forced is not None and (gold_evidence is not None or gold_links is not None):
        raise ValueError("gold_evidence_forced cannot be combined with other diagnostics")
    anchors = gold_evidence_forced if gold_evidence_forced is not None else gold_evidence
    if anchors is not None:
        if not isinstance(anchors, tuple):
            raise ValueError("Diagnostic evidence must be a tuple of spans")
        for span in anchors:
            validate_span(span, "evidence", query, answer)
    if gold_links is not None:
        if not isinstance(gold_links, tuple):
            raise ValueError("gold_links must be a tuple of links")
        for link in gold_links:
            if not isinstance(link, tuple) or len(link) != 3:
                raise ValueError("Each gold link must be a (target, aspect, evidence) tuple")
            target, aspect, evidence = link
            if target is not None:
                validate_span(target, "target", query, answer)
            if aspect is not None:
                validate_span(aspect, "aspect", query, answer)
            validate_span(evidence, "evidence", query, answer)
        if anchors is not None and set(anchors) != {link[2] for link in gold_links}:
            raise ValueError("gold_evidence and gold_links must contain the same evidence spans")


class Analyzer:
    """A trained CPU analyzer. Each call is independent of all previous calls."""

    def __init__(
        self, network: Network, vocabulary: dict[str, int], *, hidden_size: int,
        max_chars: int, training_groups: Iterable[str], answer_trained: bool,
        query_trained: bool = True, verdict_model_version: str | None = None,
        training_query_fingerprints: Iterable[str] = (), verdict_threshold: float = 0.5,
        verdict_validation_groups: Iterable[str] = (), verdict_validation_query_fingerprints: Iterable[str] = (),
    ):
        self.network = network.eval()
        self.vocabulary = vocabulary
        self.hidden_size = hidden_size
        self.max_chars = max_chars
        self.training_groups = frozenset(training_groups)
        self.answer_trained = answer_trained
        self.query_trained = query_trained
        self.verdict_model_version = verdict_model_version
        self.training_query_fingerprints = frozenset(training_query_fingerprints)
        self.verdict_threshold = verdict_threshold
        self.verdict_validation_groups = frozenset(verdict_validation_groups)
        self.verdict_validation_query_fingerprints = frozenset(verdict_validation_query_fingerprints)

    def _encode(self, text: str | None) -> torch.Tensor:
        text = text or ""
        ids = [1 if ch.isspace() else self.vocabulary.get(ch, 0) for ch in text]
        if self.network.hangul_jamo:
            rows = [(index, *hangul_jamo_ids(ch)) for index, ch in zip(ids, text)]
            return torch.tensor(rows, dtype=torch.long).reshape(-1, 4)
        return torch.tensor(ids, dtype=torch.long)

    def _prediction_inputs(
        self, query: str, answer: str | None, long_input: bool,
    ) -> tuple[str, str | None, int | None]:
        query, answer = normalize_inputs(query, answer)
        tile_size = None
        if not long_input:
            _check_length(query, answer, self.max_chars)
        elif len(query) + len(answer or "") > self.max_chars:
            tile_size = min(256, self.max_chars)
        if answer is not None and not self.answer_trained:
            raise ValueError("This checkpoint requires reviewed answers to analyze an answer.")
        return query, answer, tile_size

    def proposal_spans(self, query: str, answer: str, *, long_input: bool = False) -> dict[str, RoleProposals]:
        """Return role proposals before and after the inference score threshold."""
        query, answer, tile_size = self._prediction_inputs(query, answer, long_input)
        if answer is None:
            raise ValueError("Candidate proposals require a nonblank answer")
        options = {"tile_size": tile_size} if tile_size is not None else {}
        return self.network.proposal_spans(self._encode(query), self._encode(answer), **options)

    @torch.inference_mode()
    def predict_records(
        self, query: str, answer: str | None = None, *,
        gold_evidence: tuple[Span, ...] | None = None,
        gold_evidence_forced: tuple[Span, ...] | None = None,
        gold_links: tuple[Link, ...] | None = None, long_input: bool = False,
    ) -> tuple[str | None, list[Evaluation] | None]:
        """Return raw character offsets, optionally constraining extraction for diagnostics."""
        query, answer, tile_size = self._prediction_inputs(query, answer, long_input)
        _validate_diagnostics(query, answer, gold_evidence, gold_evidence_forced, gold_links)
        options = {"tile_size": tile_size} if tile_size is not None else {}
        query_id, records = self.network.predict(
            self._encode(query), self._encode(answer),
            gold_evidence=gold_evidence, gold_evidence_forced=gold_evidence_forced,
            gold_links=gold_links, **options,
        )
        return (LABELS[query_id] if self.query_trained else None,
                records if answer is not None else None)

    @torch.inference_mode()
    def predict_answer_verdict(self, query: str, answer: str | None = None, *, long_input: bool = False) -> dict:
        """Classify a whole answer with its query, independently of the other tasks."""
        query, answer = normalize_inputs(query, answer)
        length = len(query) + len(answer or "")
        result = {
            "status": "unavailable", "label": None, "evidence_spans": [], "reason": "missing_answer",
            "model_version": self.verdict_model_version, "input_chars": length,
            "max_chars": self.max_chars, "long_input_used": False,
        }
        if answer is None:
            return result
        if self.verdict_model_version is None:
            return {**result, "status": "unsupported", "reason": "checkpoint_has_no_answer_verdict"}
        if length > self.max_chars and not long_input:
            return {**result, "status": "failed", "reason": "input_too_long"}
        result["long_input_used"] = length > self.max_chars
        try:
            inputs = verdict_inputs(query, answer, family=self.verdict_model_version.split(":", 1)[0])
            logits, attention = self.network.predict_verdict(self._encode(query), self._encode(answer), inputs)
        except (MemoryError, RuntimeError) as error:
            if not is_allocation_failure(error):
                raise
            return {**result, "status": "failed", "reason": "out_of_memory"}
        if not (logits.isfinite().all() and attention.isfinite().all()):
            return {**result, "status": "failed", "reason": "non_finite_scores"}

        confidence, prediction = logits.softmax(0).max(0)
        label = VERDICT_LABELS[int(prediction)]
        if label != "needs_review" and float(confidence) < self.verdict_threshold:
            return {**result, "status": "needs_review", "reason": "low_confidence"}
        result["evidence_spans"] = [
            {**asdict(span), "text": answer[span.start:span.end]}
            for span in select_evidence(answer, inputs.spans, attention, query=query)
        ]
        if label == "needs_review":
            return {**result, "status": "needs_review", "reason": "insufficient_context"}
        return {**result, "status": "classified", "label": label, "reason": "model_prediction"}

    def analyze(
        self, query: str, answer: str | None = None, *, include_spans: bool = False,
        long_input: bool = False, include_answer_verdict: bool = False,
    ) -> dict:
        """Return original text; include_spans adds optional source/start/end diagnostics."""
        options = {"long_input": True} if long_input else {}
        result = {}
        if include_answer_verdict:
            query, answer = normalize_inputs(query, answer)
            result["answer_verdict"] = self.predict_answer_verdict(query, answer, **options)
            sentiment, records = None, None
            if long_input or len(query) <= self.max_chars:
                extract = self.answer_trained and answer is not None and (
                    long_input or len(query) + len(answer) <= self.max_chars
                )
                if self.query_trained or extract:
                    try:
                        sentiment, records = self.predict_records(query, answer if extract else None, **options)
                    except (MemoryError, RuntimeError) as error:
                        if not is_allocation_failure(error):
                            raise
                        tasks = {"query_sentiment": self.query_trained, "answer_evaluations": extract}
                        result["analysis_failures"] = {task: "out_of_memory" for task, active in tasks.items() if active}
        else:
            sentiment, records = self.predict_records(query, answer, **options)
        rendered = []
        for record in records or ():
            fields = {"target": record.target, "aspect": record.aspect, "evidence": record.evidence}
            item = {}
            for name, span in fields.items():
                if span is None:
                    item[name] = None
                else:
                    text = query if span.source == "query" else answer
                    item[name] = text[span.start:span.end]
            item["sentiment"] = record.sentiment
            if include_spans:
                item["spans"] = {
                    name: asdict(span) if span is not None else None
                    for name, span in fields.items()
                }
            rendered.append(item)
        return {"query_sentiment": sentiment, "answer_evaluations": None if records is None else rendered, **result}

    def save(self, path: str | Path) -> None:
        """Atomically replace the destination only after the whole checkpoint is written."""
        path = Path(path)
        payload = {
            "format": 2 if self.network.hangul_jamo else 1,
            "labels": list(LABELS), "vocabulary": self.vocabulary,
            "hidden_size": self.hidden_size, "max_chars": self.max_chars,
            "training_groups": sorted(self.training_groups),
            "contrastive_links": self.network.contrastive_links,
            "char_dropout": self.network.char_dropout,
            "hangul_jamo": self.network.hangul_jamo,
            "answer_trained": self.answer_trained, "weights": self.network.state_dict(),
        }
        if self.verdict_model_version is not None:
            payload.update(format=3, query_trained=self.query_trained,
                           verdict_model_version=self.verdict_model_version,
                           training_query_fingerprints=sorted(self.training_query_fingerprints),
                           verdict_threshold=self.verdict_threshold,
                           verdict_validation_groups=sorted(self.verdict_validation_groups),
                           verdict_validation_query_fingerprints=sorted(self.verdict_validation_query_fingerprints))
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> Analyzer:
        try:
            payload = torch.load(path, weights_only=True, map_location="cpu")
        except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
            raise ValueError(f"Cannot read checkpoint {path}. Expected a complete SentiLens .pt file.") from exc
        if not isinstance(payload, dict) or payload.get("format") not in (1, 2, 3):
            raise ValueError("Unsupported SentiLens checkpoint format.")
        if payload.get("labels") != list(LABELS):
            raise ValueError("Checkpoint sentiment labels do not match this version.")
        has_verdict = payload["format"] == 3
        version = payload.get("verdict_model_version") if has_verdict else None
        family, _, digest = version.partition(":") if isinstance(version, str) else (None, "", "")
        if has_verdict and (family not in (LEGACY_MODEL_FAMILY, POSITION_MODEL_FAMILY, MODEL_FAMILY) or not digest):
            raise ValueError("Unsupported answer verdict model version.")
        threshold = payload.get("verdict_threshold", 0.5) if has_verdict else 0.5
        if type(threshold) not in (int, float) or not 0.5 <= threshold <= 0.95:
            raise ValueError("Invalid answer verdict confidence threshold in checkpoint.")
        # Loading trained parameters should not change the caller's RNG sequence.
        with torch.random.fork_rng(devices=[]):
            net = Network(
                len(payload["vocabulary"]) + 2, payload["hidden_size"],
                contrastive_links=payload.get("contrastive_links", False),
                char_dropout=payload.get("char_dropout", 0.0),
                hangul_jamo=payload.get("hangul_jamo", False),
                verdict_family=family,
            )
        net.load_state_dict(payload["weights"])
        return cls(
            net, payload["vocabulary"], hidden_size=payload["hidden_size"],
            max_chars=payload["max_chars"], training_groups=payload["training_groups"],
            answer_trained=payload["answer_trained"],
            query_trained=payload["query_trained"] if has_verdict else True,
            verdict_model_version=version,
            training_query_fingerprints=payload["training_query_fingerprints"] if has_verdict else (),
            verdict_threshold=threshold,
            verdict_validation_groups=payload.get("verdict_validation_groups", ()) if has_verdict else (),
            verdict_validation_query_fingerprints=payload.get("verdict_validation_query_fingerprints", ()) if has_verdict else (),
        )


def train(
    examples: Iterable[Example], *, epochs: int = 24, hidden_size: int = 48,
    learning_rate: float = 0.003, max_chars: int = 384, seed: int = 17,
    contrastive_links: bool = False, char_dropout: float = 0.0, hangul_jamo: bool = False,
    verdict_validation: Iterable[Example] | None = None,
    on_epoch: Callable[[int, float], None] | None = None,
) -> Analyzer:
    """Fit the tasks with reviewed labels, including standalone whole-answer verdicts."""
    if type(epochs) is not int or epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive.")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("hidden_size must be a positive integer.")
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    rows = [r for r in prepare_examples(examples) if r.query_sentiment is not None or r.evaluations is not None
            or (r.answer_verdict is not None and r.answer is not None)]
    query_trained = any(row.query_sentiment is not None for row in rows)
    verdict_trained = any(row.answer_verdict is not None and row.answer is not None for row in rows)
    if not (query_trained or verdict_trained):
        raise ValueError("Training needs at least one reviewed query sentiment or nonblank answer verdict.")
    training_groups = {row.group_id for row in rows}
    fingerprints = {query_fingerprint(row.query) for row in rows} if verdict_trained else set()
    validation = []
    if verdict_validation is not None:
        if not verdict_trained:
            raise ValueError("Verdict calibration requires reviewed training verdicts.")
        validation = prepare_examples(verdict_validation)
        check_split_overlap(validation, training_groups, fingerprints, split="Calibration", reference="training")
        if set(LABELS) - {row.answer_verdict.label for row in validation if row.answer_verdict is not None}:
            raise ValueError("Verdict calibration requires reviewed examples of all three sentiment labels.")

    def reviewed_answer(row: Example) -> str | None:
        return row.answer if row.evaluations is not None or row.answer_verdict is not None else None

    for row in rows:
        _check_length(row.query, reviewed_answer(row), max_chars)

    chars = set()
    for row in rows:
        chars.update(row.query)
        chars.update(reviewed_answer(row) or "")
    vocabulary = {ch: idx for idx, ch in enumerate(sorted(c for c in chars if not c.isspace()), 2)}
    order = list(range(len(rows)))
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        analyzer = Analyzer(
            Network(len(vocabulary) + 2, hidden_size, contrastive_links=contrastive_links,
                    char_dropout=char_dropout, hangul_jamo=hangul_jamo,
                    verdict_family=MODEL_FAMILY if verdict_trained else None),
            vocabulary, hidden_size=hidden_size,
            max_chars=max_chars, training_groups=training_groups,
            answer_trained=any(r.evaluations is not None for r in rows),
            query_trained=query_trained,
            training_query_fingerprints=fingerprints,
        )
        batches = []
        for row in rows:
            verdict = None
            if row.answer_verdict is not None and row.answer is not None:
                verdict = (VERDICT_LABELS.index(row.answer_verdict.label or row.answer_verdict.status),
                           verdict_inputs(row.query, row.answer, row.answer_verdict.evidence_spans))
            query_id = LABELS.index(row.query_sentiment) if row.query_sentiment is not None else None
            batches.append((analyzer._encode(row.query), analyzer._encode(reviewed_answer(row)),
                            query_id, row.evaluations, verdict))
        net = analyzer.network.train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate)
        for epoch in range(1, epochs + 1):
            rng.shuffle(order)
            total = 0.0
            for idx in order:
                optimizer.zero_grad(set_to_none=True)
                loss = net.loss(*batches[idx])
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
                total += loss.detach().item()
            if on_epoch is not None:
                on_epoch(epoch, total / len(rows))
        net.eval()
    if verdict_trained:
        if validation:
            scores = []
            for row in validation:
                if row.answer is None or row.answer_verdict is None:
                    continue
                inputs = verdict_inputs(row.query, row.answer)
                logits, _ = net.predict_verdict(analyzer._encode(row.query), analyzer._encode(row.answer), inputs)
                if not logits.isfinite().all():
                    raise ValueError("Non-finite verdict scores on calibration data.")
                confidence, index = logits.softmax(0).max(0)
                scores.append((row.answer_verdict.label, VERDICT_LABELS[int(index)], float(confidence)))
            analyzer.verdict_threshold = select_verdict_threshold(scores)
            analyzer.verdict_validation_groups = frozenset(row.group_id for row in validation)
            analyzer.verdict_validation_query_fingerprints = frozenset(query_fingerprint(row.query) for row in validation)
        buffer = io.BytesIO()
        torch.save((vocabulary, max_chars, hangul_jamo, analyzer.verdict_threshold, net.state_dict()), buffer)
        analyzer.verdict_model_version = f"{MODEL_FAMILY}:{hashlib.sha256(buffer.getbuffer()).hexdigest()}"
    return analyzer
