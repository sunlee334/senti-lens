"""Query-conditioned classification and sentence-level evidence for whole answers."""

import re
from dataclasses import dataclass
from math import log
from unicodedata import normalize

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import VERDICT_LABELS, Span

_BREAK = re.compile(r"(?<=[.!?])(?=\s)|(?<=[。！？؟])|\n\s*\n")
_NUMBERED_MARKER = re.compile(r"(?:\A|(?<=[\n.!?。！？]))[ \t]*(\d{1,3}[.)][ \t]+)")
_WORD = re.compile(r"[A-Za-z0-9]+|[가-힣]+|[^\W_0-9A-Za-z가-힣]+")
_IDENTIFIER = re.compile(r"[A-Z]|[A-Za-z]+[0-9][A-Za-z0-9]*")
_MODEL_NAME = re.compile(r"[A-Z][A-Za-z]*|[A-Za-z]+[0-9][A-Za-z0-9]*")
_MODEL_TOKEN = re.compile(r"[A-Za-z0-9Ａ-Ｚａ-ｚ０-９]+(?:[-‐‑−－][A-Za-z0-9Ａ-Ｚａ-ｚ０-９]+)*")
_DASHES = str.maketrans({dash: "-" for dash in "‐‑−－"})
_RESTRICTION = re.compile(
    r"경우에만|때(?:에)?만|에서만|에게만|에 한해|한해서|한하여|한정됩니다|해야만"
    r"|\bonly (?:if|when|while|for|in|under)\b|\bprovided that\b|\bas long as\b",
    re.IGNORECASE,
)
LEGACY_MODEL_FAMILY = "answer-verdict-v1"
POSITION_MODEL_FAMILY = "answer-verdict-v2"
MODEL_FAMILY = "answer-verdict-v3"


@dataclass(frozen=True)
class VerdictInputs:
    spans: tuple[Span, ...]
    overlap: Tensor
    evidence: Tensor | None
    target_regions: tuple[tuple[int, int, int], ...] = ()
    model_spans: tuple[Span, ...] = ()
    visible_positions: tuple[int, ...] | None = None

    def model_answer_ids(self, ids: Tensor) -> Tensor:
        return ids if self.visible_positions is None else ids[list(self.visible_positions)]


def _without_numbered_markers(answer: str) -> tuple[str, tuple[int, ...] | None]:
    markers = list(_NUMBERED_MARKER.finditer(answer))
    if not markers:
        return answer, None
    visible = []
    start = 0
    for marker in markers:
        left, right = marker.span(1)
        visible.extend(range(start, left))
        start = right
    visible.extend(range(start, len(answer)))
    text = "".join(answer[position] for position in visible)
    return (text, tuple(visible)) if text.strip() else (answer, None)


def _model_name(token: re.Match) -> str:
    return normalize("NFKC", token.group()).translate(_DASHES)


def _is_identifier(name: str) -> bool:
    return (len(name) == 1 and name.isalpha()) or (
        any(char.isalpha() for char in name) and any(char.isdecimal() for char in name)
    )


def verdict_inputs(query: str, answer: str, evidence: tuple[Span, ...] = (), *,
                   family: str = MODEL_FAMILY) -> VerdictInputs:
    normalized_targets = family == MODEL_FAMILY
    if normalized_targets:
        answer, visible = _without_numbered_markers(answer)
    else:
        visible = None
    # Keep clauses and their conditions together. Never split at commas or colons.
    starts, ends = [0], []
    for boundary in _BREAK.finditer(answer):
        ends.append(boundary.start())
        starts.append(boundary.end())
    ends.append(len(answer))

    query_tokens = _WORD.findall(query)
    query_words = {word.casefold() for word in query_tokens}
    identifiers = {word.casefold() for word in query_tokens if _IDENTIFIER.fullmatch(word)}
    model_names = {word.casefold() for word in query_tokens if _MODEL_NAME.fullmatch(word)}
    if normalized_targets:
        names = [_model_name(token) for token in _MODEL_TOKEN.finditer(query)]
        identifiers = {name.casefold() for name in names if _is_identifier(name)}
        model_names = {name.casefold() for name in names}
    spans, features, target_regions = [], [], []
    for start, end in zip(starts, ends):
        original = answer[start:end]
        if not original.strip():
            continue
        start += len(original) - len(original.lstrip())
        end -= len(original) - len(original.rstrip())
        sentence_index = len(spans)
        spans.append(Span("answer", start, end))
        tokens = list(_WORD.finditer(answer, start, end))
        words = {token.group().casefold() for token in tokens}
        named = [(token.start(), token.group().casefold()) for token in tokens
                 if _MODEL_NAME.fullmatch(token.group()) or token.group().casefold() in model_names]
        identifier_matches = words & identifiers
        if normalized_targets:
            models = [(token.start(), _model_name(token)) for token in _MODEL_TOKEN.finditer(answer, start, end)]
            named = [(offset, name.casefold()) for offset, name in models
                     if _MODEL_NAME.fullmatch(name) or _is_identifier(name)]
            identifier_matches = {name for _, name in named} & identifiers
        features.append((len(words & query_words) / max(1, len(query_words)),
                         len(identifier_matches) / max(1, len(identifiers))))
        # Keep the predicate following each model name up to the next named model.
        if len({name for _, name in named}) > 1:
            boundaries = [offset for offset, _ in named[1:]] + [end]
            target_regions.extend((sentence_index, offset, boundary)
                                  for (offset, name), boundary in zip(named, boundaries) if name in model_names)
    model_spans = tuple(spans)
    source_spans = (tuple(Span("answer", visible[span.start], visible[span.end - 1] + 1) for span in spans)
                    if visible is not None else model_spans)
    target = None
    if evidence:
        # A gold span may cross a sentence boundary. Supervise all sentences it covers.
        weights = [sum(max(0, min(span.end, gold.end) - max(span.start, gold.start))
                       for gold in evidence) for span in source_spans]
        target = torch.tensor(weights, dtype=torch.float32)
        if target.sum() > 0:
            target /= target.sum()
        else:
            target = None
    return VerdictInputs(source_spans, torch.tensor(features, dtype=torch.float32), target,
                         tuple(target_regions), model_spans, visible)


def select_evidence(answer: str, spans: tuple[Span, ...], attention: Tensor, *, query: str = "") -> list[Span]:
    scores = attention.tolist()
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
    cutoff = scores[order[0]] - log(2)
    quotes = [answer[span.start:span.end] for span in spans]
    restrictions = [bool(_RESTRICTION.search(quote)) for quote in quotes]
    query_names = {_model_name(token).casefold() for token in _MODEL_TOKEN.finditer(query)}
    names = []
    for quote in quotes:
        tokens = [_model_name(token) for token in _MODEL_TOKEN.finditer(quote)]
        names.append({name.casefold() for name in tokens if _is_identifier(name)
                      or (_MODEL_NAME.fullmatch(name) and name.casefold() in query_names)})
    matched = set().union(*names) & query_names

    def joins(anchor: int, neighbor: int) -> bool:
        if not (restrictions[anchor] or restrictions[neighbor]):
            return False
        scope = names[anchor] & matched or names[anchor] or matched
        return not (scope and names[neighbor] and scope.isdisjoint(names[neighbor]))

    passages = []
    for index in sorted(index for index in order if scores[index] >= cutoff):
        left = index - 1 if index > 0 and joins(index, index - 1) else index
        right = index + 1 if index + 1 < len(spans) and joins(index, index + 1) else index
        passage = Span("answer", spans[left].start, spans[right].end)
        if passages and passage.start < passages[-1].end:
            previous = passages.pop()
            passage = Span("answer", previous.start, max(previous.end, passage.end))
        passages.append(passage)
    return passages


class VerdictHead(nn.Module):
    """Pool contextual answer states with question-conditioned sentence attention."""

    def __init__(self, hidden_size: int, *, target_regions: bool = False):
        super().__init__()
        self.sentence = nn.Linear(hidden_size * 8 + 2, hidden_size)
        self.attention = nn.Linear(hidden_size + 2, 1)
        self.classifier = nn.Linear(hidden_size, len(VERDICT_LABELS))
        self.target_projection = nn.Linear(hidden_size * 2, hidden_size, bias=False) if target_regions else None

    def forward(self, query: Tensor, answer: Tensor, inputs: VerdictInputs) -> tuple[Tensor, Tensor]:
        spans = inputs.model_spans or inputs.spans
        starts = torch.tensor([span.start for span in spans], device=answer.device)
        ends = torch.tensor([span.end for span in spans], device=answer.device)
        prefix = F.pad(answer.cumsum(0), (0, 0, 1, 0))
        sentences = (prefix[ends] - prefix[starts]) / (ends - starts).unsqueeze(1)
        context = query.mean(0).expand_as(sentences)
        overlap = inputs.overlap.to(device=answer.device, dtype=answer.dtype)
        features = self.sentence(torch.cat((sentences, context, sentences * context,
                                            (sentences - context).abs(), overlap), dim=1))
        if self.target_projection is not None and inputs.target_regions:
            indices, starts, ends = torch.tensor(inputs.target_regions, device=answer.device).T
            sums = torch.zeros_like(sentences).index_add_(0, indices, prefix[ends] - prefix[starts])
            sizes = answer.new_zeros((len(sentences),)).index_add_(0, indices, (ends - starts).to(answer.dtype))
            features = features + self.target_projection(sums / sizes.clamp_min(1).unsqueeze(1))
        features = features.tanh()
        # Let the learned scorer see identifier matches directly, even for unseen model names.
        attention = self.attention(torch.cat((features, overlap), dim=1)).squeeze(1)
        # Keep a decisive sentence influential when many background sentences are present.
        document = (2 * attention).softmax(0) @ features
        return self.classifier(document), attention
