"""Resolve localized assessments, decisions and descriptions against one question."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum, auto

from ..data import Decision, Span
from .arabic_thai import AR, TH
from .east_asian import JA, ZH
from .german import DE
from .lexicon import PENDING_RECOMMENDATION, current_view_start
from .thai import Request as ThaiRequest


@dataclass(frozen=True)
class Profile:
    signal: re.Pattern
    positive: re.Pattern
    negative: re.Pattern
    approval: re.Pattern
    disapproval: re.Pattern
    fact: re.Pattern
    reported: re.Pattern
    uncertain: re.Pattern
    conditional: re.Pattern
    personal_choice: re.Pattern
    alternative: re.Pattern
    personal: re.Pattern
    contrast: re.Pattern
    conclusion: re.Pattern
    correction: re.Pattern
    generate: re.Pattern
    neutral: re.Pattern
    query_target: re.Pattern
    answer_target: re.Pattern
    comparison_subject: re.Pattern
    aspect: re.Pattern


def _profile(forms: dict[str, str]) -> Profile:
    return Profile(**{field: re.compile(forms.get(field, r"(?!)"), re.IGNORECASE)
                      for field in Profile.__dataclass_fields__})


_JA, _ZH, _TH, _AR, _DE = map(_profile, (JA, ZH, TH, AR, DE))
_HANGUL = re.compile(r"[가-힣]")
_NON_LATIN = re.compile(r"[가-힣ぁ-ヺ\u3400-\u9fff\u0600-\u06ff\u0e00-\u0e7f]")
_LATIN_WORD = re.compile(r"[A-Za-zÄÖÜäöüß]{2,}")
_SENTENCE_END = re.compile(r"[!?。！？؟;；؛\n]+|(?<!\d)\.|\.(?!\d)")
_QUESTION = re.compile(r"[?？؟]")
_ASK_FOR_TARGET = re.compile(
    r"\s*(?:ما\s+(?:اسم|نوع|رقم)\s+ال|أي\s+\S+\s+تقصد|ماذا\s+تقصد|"
    r"หมายถึง(?:อัน|ตัว|รุ่น|สินค้า|แบบ)ไหน|どの.{1,14}を指|你指的是哪|welche\w*\s+\S+\s+meinst\s+du)", re.I,
)
_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9_-])[A-Z][A-Z0-9]*(?:[-_][A-Za-z0-9]+)*(?![A-Za-z0-9_-])")
_UNITS = {"I", "GB", "MB", "TB", "KB", "USB", "EUR", "USD", "AM", "PM", "KG", "KM", "CM", "MM", "W", "V", "HZ"}
_ENGLISH = re.compile(r"\b(?:the|they|this|that|it|you|would|recommend|excellent|great|bad|good)\b", re.I)
_PUNCT = " \t\n\r,，、،:："
_QUOTED_ID = re.compile(r"""[“„«「『"‘']\s*[A-Z][A-Z0-9_-]*\s*[”»“」』"’']""")
_COMMA = re.compile("[,，、،]")


def _language(text: str, query: str) -> Profile | None:
    # A product title may use another script while the assessment is in English or German.
    german = _DE.signal.search(text)
    if _NON_LATIN.search(text) and (german or _ENGLISH.search(text)):
        if sum(len(m[0]) for m in _LATIN_WORD.finditer(text)) > 2 * len(_NON_LATIN.findall(text)):
            if german and not _ENGLISH.search(text):
                return _DE
            return None
    if _HANGUL.search(text):
        return None
    for profile in (_TH, _AR, _JA):
        if profile.signal.search(text):
            return profile
    if _ZH.signal.search(text):
        return _JA if _JA.signal.search(query) else _ZH
    if german and not (german[0].casefold() in {"hat", "laut"} and _ENGLISH.search(text)):
        return _DE
    if _DE.signal.search(query) and not _ENGLISH.search(text):
        return _DE
    return None


def _parts(text: str, boundary: re.Pattern) -> Iterator[tuple[int, int, str]]:
    start = 0
    for match in boundary.finditer(text):
        if start < match.start():
            yield start, match.start(), match[0]
        start = match.end()
    if start < len(text):
        yield start, len(text), ""


def _ids(text: str) -> list[str]:
    return [m[0].casefold() for m in _IDENTIFIER.finditer(text) if m[0] not in _UNITS]


def _target_text(original: str, masked: str) -> str:
    if original == masked:
        return masked
    chars = list(masked)
    for match in _QUOTED_ID.finditer(original):
        chars[match.start():match.end()] = match[0]
    return "".join(chars)


def _clauses(sentence: str, targets: str, rules: Profile) -> Iterator[tuple[int, int, str]]:
    for start, stop, connector in _parts(sentence, rules.contrast):
        for comma in _COMMA.finditer(sentence, start, stop):
            following = targets[comma.end():min(stop, comma.end() + 100)].lstrip()
            begins_topic = (rules.answer_target.match(following)
                            or _IDENTIFIER.match(following.lstrip('“„«「『"‘\'')))
            new_clause = rules.personal.match(following) or rules.correction.match(following)
            if begins_topic and not new_clause:
                preceding = targets[start:comma.start()]
                new_clause = bool(_ids(preceding) or rules.answer_target.search(preceding))
            if new_clause:
                yield start, comma.start(), comma[0]
                start = comma.end()
        yield start, stop, connector


def _target(pattern: re.Pattern, text: str) -> str | None:
    match = pattern.search(text)
    return match["target"].casefold() if match else None


def _direction(text: str, positive: re.Pattern, negative: re.Pattern) -> set[str]:
    # "not good" contains "good"; keep the complete expression. Distinct
    # conflicting expressions survive and can yield a balanced assessment.
    matches = sorted([(m.start(), -m.end(), label)
                      for pat, label in ((negative, "negative"), (positive, "positive"))
                      for m in pat.finditer(text)])
    labels = set()
    end = 0
    for start, neg_end, label in matches:
        if start >= end:
            labels.add(label)
            end = -neg_end
    return labels


def _assessment(text: str, rules: Profile, *, resolve_substitute: bool = False) -> tuple[int, set[str]]:
    labels = _direction(text, rules.positive, rules.negative)
    if labels and resolve_substitute and rules.alternative.search(text):
        return (3, {"negative"}) if labels == {"positive"} else (0, set())
    if labels:
        return 3, labels
    if rules.neutral.search(text):
        return 2, {"neutral"}
    labels = _direction(text, rules.approval, rules.disapproval)
    if labels:
        return 2, labels
    if rules.fact.search(text):
        return 1, {"neutral"}
    return 0, set()


def opposing_verdict(passages: Iterable[Span], *, direct: bool) -> Decision:
    evidence = tuple(sorted(set(passages), key=lambda span: span.start))
    if direct:
        return Decision(None, "conflicting_recommendations", evidence)
    return Decision("neutral", "balanced_assessment", evidence)


class _Voice(Enum):
    WRITER = auto()
    INTRODUCING_REPORT = auto()
    REPORTED = auto()


def localized_verdict(query: str, answer: str, visible: Callable[[str], str]) -> Decision | None:
    """Return None for the existing Korean and English reader; otherwise resolve this reply."""
    masked = visible(answer)
    rules = _language(masked.strip() or answer, query)
    if rules is None:
        return None

    q = _target_text(query, visible(query))
    target_text = _target_text(answer, masked)
    query_ids = _ids(q)
    thai = ThaiRequest.read(q, len(set(query_ids)) > 1) if rules is _TH else None
    subject = _target(rules.comparison_subject, q)
    identifier = subject if subject in query_ids else (query_ids[0] if query_ids else None)
    noun = subject or _target(rules.query_target, q)
    ambiguous_names = not identifier and len(set(_ids(target_text))) > 1
    writing = bool(rules.generate.search(q))
    asks_for_alternative = bool(rules.alternative.search(q))
    best = 0
    citations: dict[str, Span] = {}
    on_topic = True
    foreign_subject = False
    delivered = False
    unresolved = False
    pending_correction = False
    reservation = None
    for left, right, ending in _parts(masked, _SENTENCE_END):
        if _QUESTION.search(ending):
            if _ASK_FOR_TARGET.match(masked, left, right):
                unresolved = True
            pending_correction = False
            continue
        sentence = masked[left:right]
        voice = _Voice.WRITER
        conditional = False
        connector = ""
        for start, stop, following in _clauses(sentence, target_text[left:right], rules):
            start += current_view_start(sentence[start:stop])
            if start == stop:
                connector = following
                continue
            text = sentence[start:stop]
            missing = ""
            if thai and not following and thai.explains_delay(text, sentence, stop):
                missing = sentence[stop:]
                stop = len(sentence)
                text += missing
            correcting = pending_correction
            pending_correction = False
            person = rules.personal.search(text)
            after_particle = bool(thai and start and not connector and person)
            writer_turn = after_particle or bool(connector and (person or rules.personal.search(connector)))
            contrast = after_particle or bool(rules.contrast.fullmatch(connector))
            connector = following
            if rules.reported.search(text):
                voice = _Voice.REPORTED if _assessment(text, rules)[0] else _Voice.INTRODUCING_REPORT
            elif writer_turn and (contrast or voice is not _Voice.INTRODUCING_REPORT):
                voice = _Voice.WRITER
            elif voice is _Voice.INTRODUCING_REPORT and _assessment(text, rules)[0]:
                voice = _Voice.REPORTED
            if (writer_turn or contrast) and not foreign_subject:
                on_topic = True
            premise = rules.personal_choice.sub(" ", text)
            pending = PENDING_RECOMMENDATION.search(text)
            if pending and rules is _AR:
                premise = PENDING_RECOMMENDATION.sub(" ", premise)
            conditional = bool(rules.conditional.search(premise) or (conditional and not contrast))

            names = set(_ids(target_text[left + start:left + stop]))
            owner = _target(rules.answer_target, text)
            if ambiguous_names and names and (not owner or owner != noun):
                on_topic = False
                foreign_subject = True
            elif identifier and names:
                on_topic = names == {identifier}
                foreign_subject = not on_topic
            elif noun and owner:
                on_topic = owner == noun
                foreign_subject = not on_topic and not rules.aspect.fullmatch(owner)
            if not on_topic or voice is not _Voice.WRITER or conditional:
                continue
            if pending and not writing:
                reservation = Span("answer", left + start, left + stop)
                citations.clear()
                best = 0
                continue
            if rules.uncertain.search(text):
                continue
            correction = rules.correction.search(text)
            if correction:
                start += correction.end()
                text = text[correction.end():]
                if not text.strip(_PUNCT):
                    pending_correction = True
                    continue
                correcting = True
            conclusion = rules.conclusion.search(text)
            if writing and not (conclusion and person):
                if any(ch.isalpha() for ch in text) and _assessment(text, rules)[0]:
                    delivered = True
                continue
            action = None
            if thai:
                predicate = rules.personal_choice.sub("", text.removesuffix(missing))
                action = thai.assess(rules.conclusion.sub("", predicate, count=1), missing_requirement=bool(missing))
            if action is None:
                strength, labels = _assessment(text, rules, resolve_substitute=not asks_for_alternative)
            else:
                strength, labels = action
                if not labels and thai.proposal:
                    unresolved = True
            if not labels or (reservation and strength < 3 and not correcting):
                continue
            reservation = None
            score = strength + (3 if strength >= 2 and conclusion else 0)
            if score < best and not correcting:
                continue
            if score > best or correcting:
                citations.clear()
                best = score
            excerpt = target_text[left + start:left + stop]
            lo = left + start + len(excerpt) - len(excerpt.lstrip(_PUNCT))
            hi = left + start + len(excerpt.rstrip(_PUNCT))
            if lo < hi:
                for label in labels:
                    citations.setdefault(label, Span("answer", lo, hi))

    if reservation:
        return Decision(None, "insufficient_context", (reservation,))
    if unresolved and best == 1:
        return Decision(None, "insufficient_context", ())
    if not citations:
        quoted = masked != answer and any(a.isalpha() and not b.isalpha() for a, b in zip(answer, masked))
        if writing and (delivered or quoted) and not (_QUESTION.search(masked) or rules.uncertain.search(masked)):
            return Decision("neutral", "generated_content", (Span("answer", 0, len(answer)),))
        return Decision(None, "insufficient_context", ())
    if len(citations) > 1:
        return opposing_verdict(citations.values(), direct=best in {3, 6})
    label, span = next(iter(citations.items()))
    if label == "neutral":
        reason = "factual_response" if best == 1 else "balanced_assessment"
    elif best in {3, 6}:
        reason = "direct_recommendation" if label == "positive" else "direct_rejection"
    else:
        reason = "author_assessment"
    return Decision(label, reason, (span,))
