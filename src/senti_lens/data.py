"""Read UTF-8 JSONL annotations with source-local Unicode character offsets."""

import json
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
class Evaluation:
    target: Span | None
    aspect: Span | None
    evidence: Span
    sentiment: str


@dataclass(frozen=True)
class Example:
    query: str
    answer: str | None
    query_sentiment: str | None
    evaluations: tuple[Evaluation, ...] | None
    query_language: str
    answer_language: str | None
    group_id: str
    query_holder: str | None = None
    answer_kind: str | None = None
    query_only_target: bool | None = None
    query_review: str | None = None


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


def validate_span(span: Span, field: str, query: str, answer: str) -> Span:
    """Check a source-local diagnostic or annotation span against the original input."""
    if not isinstance(span, Span):
        raise ValueError(f"{field} must be a Span")
    allowed = ("answer",) if field == "evidence" else ("query", "answer")
    _choice(span.source, allowed, f"{field}.source")
    start, end = span.start, span.end
    text = query if span.source == "query" else answer
    if type(start) is not int or type(end) is not int:
        raise ValueError(f"{field} offsets must be integers")
    if not valid_bounds(start, end, len(text)):
        raise ValueError(f"{field} must satisfy 0 <= start < end <= {len(text)}")
    if not text[start:end].strip():
        raise ValueError(f"{field} must include a non-whitespace character")
    return span


def _span(obj, field: str) -> Span:
    _fields(obj, field, ("source", "start", "end"))
    return Span(**obj)


def _parse(row: dict) -> Example:
    _fields(row, "example", ("query", "query_language", "group_id"), (
        "answer", "answer_language", "query_sentiment", "answer_evaluations",
        "query_holder", "answer_kind", "query_only_target", "query_review",
    ))
    raw = row.get("answer_evaluations")
    records = None
    if raw is not None:
        if not isinstance(raw, list):
            raise ValueError("use a list for a reviewed answer; omit answer_evaluations for an unreviewed answer")
        records = []
        for index, item in enumerate(raw):
            try:
                _fields(item, "evaluation", ("target", "aspect", "evidence", "sentiment"))
                target = None if item["target"] is None else _span(item["target"], "target")
                aspect = None if item["aspect"] is None else _span(item["aspect"], "aspect")
                records.append(Evaluation(target, aspect, _span(item["evidence"], "evidence"), item["sentiment"]))
            except ValueError as exc:
                raise ValueError(f"answer_evaluations[{index}]: {exc}") from exc
    elif "answer_evaluations" in row:
        _, answer = normalize_inputs(row["query"], row.get("answer"))
        if answer is not None:
            raise ValueError("omit answer_evaluations for an unreviewed answer")

    return Example(
        row["query"], row.get("answer"), row.get("query_sentiment"),
        tuple(records) if records is not None else None, row["query_language"],
        row.get("answer_language"), row["group_id"], row.get("query_holder"),
        row.get("answer_kind"), row.get("query_only_target"), row.get("query_review"),
    )


def _validate_example(example: Example) -> Example:
    if not isinstance(example, Example):
        raise ValueError("expected an Example")
    query, answer = normalize_inputs(example.query, example.answer)
    if not isinstance(example.group_id, str) or not example.group_id.strip():
        raise ValueError("group_id must be a nonblank string")
    _choice(example.query_language, LANGUAGES, "query_language")
    if answer is not None:
        _choice(example.answer_language, LANGUAGES, "answer_language")
    elif example.answer_language is not None:
        raise ValueError("answer_language must be null or omitted without an answer")
    if example.query_sentiment is not None:
        _choice(example.query_sentiment, LABELS, "query_sentiment")
    if example.query_review is not None:
        _choice(example.query_review, ("tie",), "query_review")
        if example.query_sentiment is not None:
            raise ValueError("query_review=tie cannot have a query_sentiment")
    if example.query_holder is not None:
        _choice(example.query_holder, ("self", "other", "both"), "query_holder")

    evaluations = example.evaluations
    if evaluations is not None:
        if answer is None:
            raise ValueError("answer_evaluations must be null or omitted without an answer")
        if not isinstance(evaluations, tuple):
            raise ValueError("evaluations must be a tuple of Evaluation records")
        links = set()
        for index, record in enumerate(evaluations):
            try:
                if not isinstance(record, Evaluation):
                    raise ValueError("expected an Evaluation")
                if record.target is not None:
                    validate_span(record.target, "target", query, answer)
                if record.aspect is not None:
                    validate_span(record.aspect, "aspect", query, answer)
                validate_span(record.evidence, "evidence", query, answer)
                _choice(record.sentiment, LABELS, "sentiment")
                link = record.target, record.aspect, record.evidence
                if link in links:
                    raise ValueError("duplicate target/aspect/evidence link")
                links.add(link)
            except ValueError as exc:
                raise ValueError(f"answer_evaluations[{index}]: {exc}") from exc

    if example.answer_kind is not None:
        _choice(example.answer_kind, ("factual_only",), "answer_kind")
        if evaluations != ():
            raise ValueError("factual_only requires a reviewed, empty answer_evaluations list")
    if example.query_only_target is not None:
        if type(example.query_only_target) is not bool or evaluations is None:
            raise ValueError("query_only_target requires a boolean and a reviewed answer")
        if example.query_only_target and not any(r.target and r.target.source == "query" for r in evaluations):
            raise ValueError("query_only_target=true requires a query-source target")
    return replace(example, answer=answer) if answer != example.answer else example


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field: {key}")
        obj[key] = value
    return obj


_ANNOTATION_FIELDS = (
    "query_language", "answer_language", "query_sentiment", "query_review",
    "evaluations", "query_holder", "answer_kind", "query_only_target",
)


def _record_order(record: Evaluation) -> tuple:
    return tuple((s.source, s.start, s.end) if s else ("", 0, 0)
                 for s in (record.target, record.aspect, record.evidence)) + (record.sentiment,)


def _merge_observation(rows: list[tuple[str, Example]]) -> Example:
    """Merge compatible supplied fields and retain the actual source of a conflict."""
    first = rows[0][1]
    if len(rows) == 1:
        return first
    seen = {}
    values = {}
    origins = {}
    for location, row in rows:
        annotations = {name: getattr(row, name) for name in _ANNOTATION_FIELDS
                       if getattr(row, name) is not None}
        signature = tuple((name, frozenset(value) if name == "evaluations" else value)
                          for name, value in annotations.items())
        if signature in seen:
            raise ValueError(f"{location}: duplicate example (first at {seen[signature]})")
        seen[signature] = location
        for field, value in annotations.items():
            if field not in values:
                values[field] = value
                origins[field] = location
            elif values[field] != value:
                if field == "evaluations" and set(values[field]) == set(value):
                    values[field] = tuple(sorted(value, key=_record_order))
                    continue
                name = "answer_evaluations" if field == "evaluations" else field
                raise ValueError(f"{location}: conflicting {name} (also supplied at {origins[field]})")
        if "query_sentiment" in origins and "query_review" in origins:
            raise ValueError(f"{origins['query_review']}: query_review=tie conflicts with "
                             f"query_sentiment at {origins['query_sentiment']}")
    return replace(first, **values)


def _collect(rows: Iterable[tuple[str, Example]], *, merge_complementary: bool) -> list[Example]:
    observations = {}
    for location, row in rows:
        try:
            row = _validate_example(row)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
        key = row.group_id, row.query, row.answer
        group = observations.setdefault(key, [])
        if group and not merge_complementary:
            raise ValueError(f"{location}: duplicate group observation (first at {group[0][0]})")
        group.append((location, row))
    return [_merge_observation(group) for group in observations.values()]


def prepare_examples(examples: Iterable[Example]) -> list[Example]:
    """Validate direct Python annotations and combine partial reviews of the same text."""
    return _collect(((f"row {n}", row) for n, row in enumerate(examples, 1)),
                    merge_complementary=True)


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


def load_jsonl(path: str | Path, *, merge_complementary: bool = True) -> list[Example]:
    """Load validated annotations. Set merge_complementary=False for one-row-per-source packets."""
    return _collect(_jsonl_rows(path), merge_complementary=merge_complementary)
