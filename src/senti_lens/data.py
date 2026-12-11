"""Read UTF-8 JSONL annotations with source-local Unicode character offsets."""

import hashlib
import json
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
LANGUAGES = ("en", "ko", "ar", "th", "mixed")


@dataclass(frozen=True)
class Span:
    source: str
    start: int
    end: int


@dataclass(frozen=True)
class VerdictAnnotation:
    status: str
    label: str | None
    evidence_spans: tuple[Span, ...] = ()


@dataclass(frozen=True)
class Example:
    query: str
    answer: str | None
    query_language: str
    answer_language: str | None
    group_id: str
    answer_verdict: VerdictAnnotation | None = None
    observation_id: str | None = None


def normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def query_fingerprint(query: str) -> str:
    return hashlib.sha256(normalized_text(query).encode("utf-8")).hexdigest()


def valid_bounds(start: int, end: int, length: int) -> bool:
    """True when [start, end) selects a nonempty part of a length-character text."""
    return 0 <= start < end <= length


def normalize_inputs(query: str, answer: str | None = None) -> tuple[str, str | None]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonblank string")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("answer must be a string or null")
    return query, answer if answer and answer.strip() else None


def _fields(obj, name, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be an object")
    missing = set(required).difference(obj)
    unexpected = obj.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"{name} is missing {', '.join(sorted(missing))}")
    if unexpected:
        raise ValueError(f"unknown {name} field: {', '.join(sorted(unexpected))}")


def _choice(value, allowed, field):
    if value not in allowed:
        raise ValueError(f"{field} must be one of {', '.join(allowed)}")
    return value


def validate_span(span: Span, answer: str) -> None:
    """Check an annotated evidence span against the original reply."""
    field = "answer_verdict.evidence_spans"
    if not isinstance(span, Span):
        raise ValueError(f"{field} must contain Span values")
    _choice(span.source, ("answer",), f"{field}.source")
    if type(span.start) is not int or type(span.end) is not int:
        raise ValueError(f"{field} offsets must be integers")
    if not valid_bounds(span.start, span.end, len(answer)):
        raise ValueError(f"{field} must satisfy 0 <= start < end <= {len(answer)}")
    if not answer[span.start:span.end].strip():
        raise ValueError(f"{field} must include a non-whitespace character")


def _verdict(obj) -> VerdictAnnotation | None:
    if obj is None:
        return None
    _fields(obj, "answer_verdict", ("status", "label"), ("evidence_spans",))
    raw_spans = obj.get("evidence_spans", [])
    if not isinstance(raw_spans, list):
        raise ValueError("answer_verdict.evidence_spans must be a list")
    for span in raw_spans:
        _fields(span, "answer_verdict.evidence_spans", ("source", "start", "end"))
    return VerdictAnnotation(obj["status"], obj["label"], tuple(Span(**span) for span in raw_spans))


def _parse(row: dict) -> Example:
    _fields(row, "example", ("query", "query_language", "group_id"),
            ("answer", "answer_language", "answer_verdict", "observation_id"))
    return Example(
        query=row["query"], answer=row.get("answer"),
        query_language=row["query_language"], answer_language=row.get("answer_language"),
        group_id=row["group_id"], answer_verdict=_verdict(row.get("answer_verdict")),
        observation_id=row.get("observation_id"),
    )


def _validate_verdict(verdict: VerdictAnnotation, answer: str | None) -> VerdictAnnotation:
    if not isinstance(verdict, VerdictAnnotation):
        raise ValueError("answer_verdict must be a VerdictAnnotation")
    status = _choice(verdict.status, ("classified", "needs_review", "unavailable"), "answer_verdict.status")
    if status == "classified":
        _choice(verdict.label, LABELS, "answer_verdict.label")
    elif verdict.label is not None:
        raise ValueError(f"answer_verdict.label must be null for {status}")
    if (answer is None) != (status == "unavailable"):
        raise ValueError("answer_verdict.status must be unavailable exactly when the answer is blank or absent")
    spans = verdict.evidence_spans
    if not isinstance(spans, tuple):
        raise ValueError("answer_verdict.evidence_spans must be a tuple of spans")
    if spans and answer is None:
        raise ValueError("answer_verdict.evidence_spans require a nonblank answer")
    for span in spans:
        validate_span(span, answer)
    if len(set(spans)) != len(spans):
        raise ValueError("duplicate answer_verdict.evidence_spans")
    return replace(verdict, evidence_spans=tuple(sorted(spans, key=lambda span: (span.start, span.end))))


def _validate_example(example: Example) -> Example:
    if not isinstance(example, Example):
        raise ValueError("expected an Example")
    _, answer = normalize_inputs(example.query, example.answer)
    if not isinstance(example.group_id, str) or not example.group_id.strip():
        raise ValueError("group_id must be a nonblank string")
    if example.observation_id is not None and (
        not isinstance(example.observation_id, str) or not example.observation_id.strip()
    ):
        raise ValueError("observation_id must be a nonblank string")
    _choice(example.query_language, LANGUAGES, "query_language")
    if answer is not None:
        _choice(example.answer_language, LANGUAGES, "answer_language")
    elif example.answer_language is not None:
        raise ValueError("answer_language must be null or omitted without an answer")
    verdict = example.answer_verdict
    if verdict is not None:
        verdict = _validate_verdict(verdict, answer)
    return replace(example, answer=answer, answer_verdict=verdict)


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field: {key}")
        obj[key] = value
    return obj


def _merge_observation(rows: list[tuple[str, Example]]) -> Example:
    first_location, first = rows[0]
    if len(rows) == 1:
        return first

    seen = {}
    verdict = None
    verdict_location = None
    for location, row in rows:
        for field in ("query_language", "answer_language"):
            if getattr(row, field) != getattr(first, field):
                raise ValueError(f"{location}: conflicting {field} (also supplied at {first_location})")

        candidate = row.answer_verdict
        if candidate in seen:
            raise ValueError(f"{location}: duplicate example (first at {seen[candidate]})")
        seen[candidate] = location
        if candidate is None:
            continue
        if verdict is not None:
            if (candidate.status, candidate.label) != (verdict.status, verdict.label) or (
                candidate.evidence_spans and verdict.evidence_spans
            ):
                raise ValueError(f"{location}: conflicting answer_verdict (also supplied at {verdict_location})")
            if not candidate.evidence_spans:
                continue
        verdict, verdict_location = candidate, location
    return replace(first, answer_verdict=verdict)


def _collect(rows: Iterable[tuple[str, Example]]) -> list[Example]:
    observations = {}
    for location, row in rows:
        try:
            row = _validate_example(row)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
        key = (row.group_id, row.observation_id) if row.observation_id is not None else (
            row.group_id, row.query, row.answer,
        )
        group = observations.setdefault(key, [])
        if group and (row.query, row.answer) != (group[0][1].query, group[0][1].answer):
            raise ValueError(f"{location}: observation_id has different input text (first at {group[0][0]})")
        group.append((location, row))
    return [_merge_observation(group) for group in observations.values()]


def prepare_examples(examples: Iterable[Example]) -> list[Example]:
    """Validate direct Python annotations and combine partial reviews of the same text."""
    return _collect((f"row {n}", row) for n, row in enumerate(examples, 1))


def _jsonl_rows(path: str | Path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                row = _parse(json.loads(line, object_pairs_hook=_unique_keys))
            except ValueError as exc:
                raise ValueError(f"{location}: {exc}") from exc
            yield location, row


def load_jsonl(path: str | Path) -> list[Example]:
    """Load validated observations and merge complementary verdict annotations."""
    return _collect(_jsonl_rows(path))
