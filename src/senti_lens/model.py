"""Character encoding, sentiment classification, and span-based opinion extraction."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain, islice, product
from math import isfinite, sqrt
from unicodedata import normalize

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import LABELS, Evaluation, Span
from .verdict import LEGACY_MODEL_FAMILY, VerdictHead, VerdictInputs

Link = tuple[Span | None, Span | None, Span]
SPAN_ROLES = ("target", "aspect", "evidence")


def is_allocation_failure(error: BaseException) -> bool:
    return (isinstance(error, (MemoryError, torch.OutOfMemoryError))
            or "DefaultCPUAllocator: can't allocate memory" in str(error))


@dataclass(frozen=True)
class RoleProposals:
    """Top-ranked valid spans and those admitted to the inference link stage."""

    top_k: tuple[Span, ...]
    accepted: tuple[Span, ...]


@dataclass
class _SpanFactors:
    """One-dimensional features shared by all start/end score tiles."""

    left: Tensor
    right: Tensor
    start_bias: Tensor
    end_bias: Tensor
    positions: Tensor
    prefix: Tensor
    in_answer: Tensor


def _tile_flat_index(local, width: int, row_start: int, col_start: int, length: int):
    """Map row-major indices of a rectangular tile into the full score matrix."""
    return (row_start + local // width) * length + col_start + local % width


def _tile_top_k(scores: Tensor, limit: int) -> Tensor:
    """Keep the smallest row-major indices when scores tie at the cutoff."""
    flat = scores.flatten()
    count = min(limit, flat.numel())
    cutoff = flat.topk(count).values[-1]
    higher = (flat > cutoff).nonzero().flatten()
    if not cutoff.isfinite():
        return higher
    tied = (flat == cutoff).nonzero().flatten()
    return torch.cat((higher, tied[:count - higher.numel()]))


_JAMO_IDS = {
    chr(code): index for index, code in enumerate(chain(
        range(0x1100, 0x1113), range(0x1161, 0x1176), range(0x11A8, 0x11C3)
    ), 1)
}


def hangul_jamo_ids(char: str) -> tuple[int, int, int]:
    """Return initial, medial and optional final ids for one original code point."""
    if not "\uac00" <= char <= "\ud7a3":
        return 0, 0, 0
    pieces = normalize("NFD", char)
    return _JAMO_IDS[pieces[0]], _JAMO_IDS[pieces[1]], _JAMO_IDS.get(pieces[2:], 0)


def _span_key(span: Span | None) -> tuple[int, int, int]:
    if span is None:
        return 2, 0, 0
    return int(span.source == "answer"), span.start, span.end


def _link_key(link: Link) -> tuple:
    target, aspect, evidence = link
    return _span_key(evidence), _span_key(target), _span_key(aspect)


def _contrastive_pairs(gold: set[Link], candidates: list[list[Span]],
                       limit: int) -> list[tuple[Link, Link]]:
    """Pair a gold link with at most one incorrect substitution per role."""
    ordered = sorted(gold, key=_link_key)
    pairs = []
    for role, proposals in enumerate(candidates):
        # Try real annotated spans first, even when the proposal head missed them.
        annotated = dict.fromkeys(link[role] for link in ordered if link[role] is not None)
        alternatives = list(islice(annotated, limit))
        if role < 2:
            alternatives.append(None)
        alternatives.extend(proposals[:limit])
        for link in ordered:
            for alternative in alternatives:
                changed = link[:role] + (alternative,) + link[role + 1:]
                if changed not in gold:
                    pairs.append((link, changed))
                    break
    return pairs


def _bounds(span: Span, query_length: int) -> tuple[int, int]:
    offset = query_length if span.source == "answer" else 0
    return offset + span.start, offset + span.end


def _source_span(index: int, length: int, query_length: int) -> Span:
    start, last = divmod(index, length)
    if start < query_length:
        return Span("query", start, last + 1)
    return Span("answer", start - query_length, last + 1 - query_length)


def _detection_loss(scores: Tensor, positive_indices: list[int]) -> Tensor:
    """Train on all gold items and the most confusable negative items."""
    flat = scores.reshape(-1)
    negative = flat.detach().isfinite()
    loss = flat.new_zeros(())
    if positive_indices:
        positive = torch.tensor(positive_indices, device=flat.device)
        loss = F.softplus(-flat[positive]).mean()
        negative[positive] = False
    negatives = flat[negative]
    if negatives.numel():
        count = min(negatives.numel(), max(8, 3 * len(positive_indices)))
        loss = loss + F.softplus(negatives.topk(count).values).mean()
    return loss


class Network(nn.Module):
    """A shared from-scratch BiGRU with conditioned span and relation heads.

    At inference each role proposes its best 12 spans with positive logits.
    Every span wholly within a source is considered regardless of its width.
    Training includes every gold tuple, even if proposal pruning misses it.
    """

    proposal_limit = 12

    def __init__(self, vocab_size: int, hidden_size: int, *, contrastive_links: bool = False,
                 char_dropout: float = 0.0, hangul_jamo: bool = False, verdict_family: str | None = None):
        super().__init__()
        if not 0 <= char_dropout <= 1:
            raise ValueError("char_dropout must be between 0 and 1.")
        self.contrastive_links = contrastive_links
        self.char_dropout = char_dropout
        self.hangul_jamo = hangul_jamo
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.encoder = nn.GRU(hidden_size, hidden_size, bidirectional=True, batch_first=True)
        self.query_head = nn.Linear(hidden_size * 2, len(LABELS))
        self.extract_features = nn.Linear(hidden_size * 6, hidden_size)
        self.source_embedding = nn.Embedding(2, hidden_size)

        self.start = nn.Linear(hidden_size, 3 * hidden_size)
        self.end = nn.Linear(hidden_size, 3 * hidden_size)
        self.boundaries = nn.Linear(hidden_size, 6)
        self.width_bias = nn.Embedding(16, 3)
        nn.init.zeros_(self.width_bias.weight)

        self.span_embedding = nn.Linear(hidden_size * 3, hidden_size)
        self.null_spans = nn.Parameter(torch.empty(2, hidden_size))
        nn.init.normal_(self.null_spans, std=0.1)
        self.relations = nn.Sequential(
            nn.Linear(6 * hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1 + len(LABELS)),
        )
        self.jamo_embedding = (
            nn.Embedding(len(_JAMO_IDS) + 1, hidden_size, padding_idx=0) if hangul_jamo else None
        )
        self.verdict_head = (
            VerdictHead(hidden_size, target_regions=verdict_family != LEGACY_MODEL_FAMILY) if verdict_family else None
        )

    def _encode(self, ids: Tensor, *, training: bool = False) -> Tensor:
        characters = ids[:, 0] if self.hangul_jamo else ids
        if training and self.training and self.char_dropout:
            dropped = torch.rand(characters.shape, device=characters.device) < self.char_dropout
            characters = characters.masked_fill(dropped & (characters > 1), 0)
        embedded = self.embedding(characters)
        if self.jamo_embedding is not None:
            embedded = embedded + self.jamo_embedding(ids[:, 1:]).sum(dim=1)
        states, _ = self.encoder(embedded.unsqueeze(0))
        return states.squeeze(0)

    def _features(self, query: Tensor, answer: Tensor) -> Tensor:
        states = torch.cat((query, answer))
        context = torch.cat((query.mean(0), answer.mean(0))).expand(len(states), -1)
        sources = (torch.arange(len(states), device=states.device) >= len(query)).long()
        return (self.extract_features(torch.cat((states, context), dim=-1))
                + self.source_embedding(sources)).tanh()

    def _span_factors(self, states: Tensor, query_ids: Tensor, answer_ids: Tensor) -> _SpanFactors:
        length, hidden = states.shape
        left = self.start(states).reshape(length, 3, hidden).transpose(0, 1)
        right = self.end(states).reshape(length, 3, hidden).permute(1, 2, 0)
        start_bias, end_bias = self.boundaries(states).T.split(3)
        positions = torch.arange(length, device=states.device)
        # Each code point has one id. Position 1 in the vocabulary is whitespace.
        characters = torch.cat((query_ids, answer_ids))
        if self.hangul_jamo:
            characters = characters[:, 0]
        prefix = F.pad((characters != 1).long().cumsum(0), (1, 0))
        return _SpanFactors(left, right, start_bias, end_bias, positions, prefix,
                            positions >= len(query_ids))

    def _score_tile(self, factors: _SpanFactors, rows: slice, cols: slice) -> Tensor:
        left = factors.left[:, rows, :]
        right = factors.right[:, :, cols]
        scores = torch.bmm(left, right) / sqrt(left.shape[-1])
        widths = factors.positions[cols][None, :] - factors.positions[rows][:, None] + 1
        buckets = widths.clamp_min(1).float().log2().long().clamp_max(15)
        scores = (scores + factors.start_bias[:, rows, None] + factors.end_bias[:, None, cols]
                  + self.width_bias(buckets).permute(2, 0, 1))
        has_text = factors.prefix[1:][cols][None, :] > factors.prefix[:-1][rows][:, None]
        row_in_answer = factors.in_answer[rows][:, None]
        valid = (widths > 0) & has_text & (row_in_answer == factors.in_answer[cols][None, :])
        allowed = torch.stack((valid, valid, valid & row_in_answer))
        return scores.masked_fill(~allowed, -torch.inf)

    def _span_scores(self, states: Tensor, query_ids: Tensor, answer_ids: Tensor) -> Tensor:
        return self._score_tile(self._span_factors(states, query_ids, answer_ids),
                                slice(None), slice(None))

    def _inference_proposals(self, states: Tensor, query_ids: Tensor, answer_ids: Tensor,
                             tile_size: int | None) -> dict[str, RoleProposals]:
        query_length = len(query_ids)
        if tile_size is None:
            scores = self._span_scores(states, query_ids, answer_ids)
            return {
                role: self._proposals(values, query_length)
                for role, values in zip(SPAN_ROLES, scores)
            }

        factors = self._span_factors(states, query_ids, answer_ids)
        length = len(states)
        best = {role: [] for role in SPAN_ROLES}
        for row_start in range(0, length, tile_size):
            rows = slice(row_start, row_start + tile_size)
            # A span ends at or after its start. Blocks below the diagonal are empty.
            for col_start in range(row_start, length, tile_size):
                cols = slice(col_start, col_start + tile_size)
                tile = self._score_tile(factors, rows, cols)
                for role, scores in zip(SPAN_ROLES, tile):
                    local = _tile_top_k(scores, self.proposal_limit)
                    indices = _tile_flat_index(local, scores.shape[1], row_start, col_start, length)
                    values = scores.flatten()[local]
                    # Ascending tuple order gives descending score, then global row-major index.
                    best[role].extend(zip((-values).tolist(), indices.tolist()))
                    best[role].sort()
                    del best[role][self.proposal_limit:]

        result = {}
        for role, ranked in best.items():
            top = []
            accepted = []
            for negative_score, index in ranked:
                span = _source_span(index, length, query_length)
                top.append(span)
                if negative_score < 0:
                    accepted.append(span)
            result[role] = RoleProposals(tuple(top), tuple(accepted))
        return result

    def _proposals(self, scores: Tensor, query_length: int) -> RoleProposals:
        flat = scores.detach().flatten()
        values, indices = flat.topk(min(self.proposal_limit, flat.numel()))
        top = []
        accepted = []
        for value, index in zip(values.tolist(), indices.tolist()):
            if value == -torch.inf:
                continue
            span = _source_span(index, scores.shape[0], query_length)
            if isfinite(value):
                top.append(span)
            if value > 0:
                accepted.append(span)
        return RoleProposals(tuple(top), tuple(accepted))

    def _link_scores(self, links: list[Link], states: Tensor, query_length: int) -> Tensor:
        spans = sorted({s for link in links for s in link if s is not None}, key=_span_key)
        lookup = {span: index for index, span in enumerate(spans)}
        starts, ends = torch.tensor(
            [_bounds(span, query_length) for span in spans], device=states.device
        ).T
        prefix = F.pad(states.cumsum(0), (0, 0, 1, 0))
        means = (prefix[ends] - prefix[starts]) / (ends - starts).unsqueeze(1)
        endpoints = torch.cat((states[starts], states[ends - 1], means), dim=1)
        vectors = torch.cat((self.span_embedding(endpoints).tanh(), self.null_spans))
        indices = torch.tensor([
            (lookup.get(t, len(spans)), lookup.get(a, len(spans) + 1), lookup[e])
            for t, a, e in links
        ], device=states.device)
        target, aspect, evidence = vectors[indices].unbind(1)
        features = torch.cat(
            (target, aspect, evidence, target * evidence, aspect * evidence, target * aspect),
            dim=1,
        )
        return self.relations(features)

    def loss(self, query_ids: Tensor, answer_ids: Tensor, query_label: int | None,
             evaluations: tuple[Evaluation, ...] | None,
             verdict: tuple[int, VerdictInputs] | None = None) -> Tensor:
        query = self._encode(query_ids, training=True)
        loss = query.new_zeros(())
        if query_label is not None:
            label = query_ids.new_tensor([query_label])
            loss = F.cross_entropy(self.query_head(query.mean(0)).unsqueeze(0), label)
        if evaluations is None and verdict is None:
            if query_label is None:
                raise ValueError("This example has no reviewed labels")
            return loss
        if answer_ids.numel() == 0:
            raise ValueError("Reviewed answer labels require a nonempty answer")

        answer = self._encode(answer_ids, training=True) if evaluations is not None else None
        if verdict is not None:
            expected, inputs = verdict
            verdict_answer = answer
            if verdict_answer is None or inputs.visible_positions is not None:
                verdict_answer = self._encode(inputs.model_answer_ids(answer_ids), training=True)
            logits, attention = self.verdict_head(query, verdict_answer, inputs)
            loss = loss + F.cross_entropy(logits, query_ids.new_tensor(expected))
            if inputs.evidence is not None:
                loss = loss + F.cross_entropy(attention, inputs.evidence.to(attention))
        if evaluations is None:
            return loss

        states = self._features(query, answer)
        scores = self._span_scores(states, query_ids, answer_ids)
        gold = {(row.target, row.aspect, row.evidence): row.sentiment for row in evaluations}
        candidates = []
        for role, role_scores in enumerate(scores):
            gold_spans = {link[role] for link in gold if link[role] is not None}
            positives = []
            for span in sorted(gold_spans, key=_span_key):
                start, end = _bounds(span, len(query))
                positives.append(start * len(states) + end - 1)
            loss = loss + _detection_loss(role_scores, positives) / 3
            candidates.append(list(self._proposals(role_scores, len(query)).top_k))

        targets, aspects, evidence = candidates
        # Include gold links directly; the Cartesian product stays bounded even
        # in documents containing many gold spans that did not survive pruning.
        possible = set(product([None, *targets], [None, *aspects], evidence))
        possible.update(gold)
        pairs = (
            _contrastive_pairs(set(gold), candidates, self.proposal_limit)
            if self.contrastive_links else []
        )
        possible.update(negative for _, negative in pairs)
        links = sorted(possible, key=_link_key)
        if not links:
            return loss
        relation = self._link_scores(links, states, len(query))
        positives = [i for i, link in enumerate(links) if link in gold]
        loss = loss + _detection_loss(relation[:, 0], positives)
        if pairs:
            indices = {link: i for i, link in enumerate(links)}
            correct, incorrect = query_ids.new_tensor([
                (indices[pos], indices[neg]) for pos, neg in pairs
            ]).T
            loss = loss + F.softplus(relation[incorrect, 0] - relation[correct, 0]).mean()
        if positives:
            polarities = query_ids.new_tensor([LABELS.index(gold[links[i]]) for i in positives])
            loss = loss + F.cross_entropy(relation[positives, 1:], polarities)
        return loss

    @torch.inference_mode()
    def predict_verdict(self, query_ids: Tensor, answer_ids: Tensor,
                        inputs: VerdictInputs) -> tuple[Tensor, Tensor]:
        return self.verdict_head(self._encode(query_ids), self._encode(inputs.model_answer_ids(answer_ids)), inputs)

    @torch.inference_mode()
    def proposal_spans(self, query_ids: Tensor, answer_ids: Tensor, *,
                       tile_size: int | None = None) -> dict[str, RoleProposals]:
        query = self._encode(query_ids)
        states = self._features(query, self._encode(answer_ids))
        return self._inference_proposals(states, query_ids, answer_ids, tile_size)

    @torch.inference_mode()
    def predict(self, query_ids: Tensor, answer_ids: Tensor, *,
                gold_evidence: tuple[Span, ...] | None = None,
                gold_evidence_forced: tuple[Span, ...] | None = None,
                gold_links: tuple[Link, ...] | None = None,
                tile_size: int | None = None) -> tuple[int, list[Evaluation]]:
        query = self._encode(query_ids)
        query_label = int(self.query_head(query.mean(0)).argmax())
        anchors = gold_evidence_forced if gold_evidence_forced is not None else gold_evidence
        if not answer_ids.numel() or gold_links == () or anchors == ():
            return query_label, []
        states = self._features(query, self._encode(answer_ids))
        if gold_links is not None:
            links = sorted(set(gold_links), key=_link_key)
            polarity = self._link_scores(links, states, len(query))[:, 1:].argmax(1)
            return query_label, [
                Evaluation(t, a, e, LABELS[p]) for (t, a, e), p in zip(links, polarity.tolist())
            ]

        proposals = self._inference_proposals(states, query_ids, answer_ids, tile_size)
        targets = (None, *proposals["target"].accepted)
        aspects = (None, *proposals["aspect"].accepted)
        evidence = proposals["evidence"].accepted if anchors is None else set(anchors)
        rows = []
        for span in sorted(evidence, key=_span_key):
            links = sorted(product(targets, aspects, [span]), key=_link_key)
            relation = self._link_scores(links, states, len(query))
            active = (relation[:, 0] > 0).nonzero().flatten()
            if gold_evidence_forced is not None and not active.numel():
                active = relation[:, 0].argmax().reshape(1)
            polarity = relation[active, 1:].argmax(1).tolist()
            for index, p in zip(active.tolist(), polarity):
                t, a, e = links[index]
                rows.append(Evaluation(t, a, e, LABELS[p]))
        return query_label, rows
