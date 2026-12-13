from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """A half-open range of Unicode code points in the named source."""

    source: str
    start: int
    end: int


@dataclass(frozen=True)
class Decision:
    label: str | None
    reason: str
    spans: tuple[Span, ...]


def normalize_inputs(query: str, answer: str | None = None) -> tuple[str, str | None]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonblank string")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("answer must be a string or null")
    return query, answer if answer and answer.strip() else None
