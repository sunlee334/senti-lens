"""Deterministic surface rules for the current question and answer."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from unicodedata import normalize

from . import rules_lexicon as lex
from .choice import read_choices
from .data import Span
from .reply_purpose import read_reply_purpose


@dataclass(frozen=True)
class Decision:
    label: str | None
    reason: str
    spans: tuple[Span, ...]


@dataclass(frozen=True)
class Mention:
    name: str
    span: Span


@dataclass(frozen=True)
class Opinion:
    label: str
    aspect: Span | None
    entity: str
    use: str
    strength: int
    conclusion: bool
    context: Span
    compared_with: str = ""
    required_use: str = ""
    explicit_stance: bool = False
    behavioral_intent: bool = False


# Only one-to-one substitutions are allowed on the working copy.
_TRANSLATE = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
_TRANSLATE.update({ord(c): "-" for c in "‐‑‒–—−"})
_TRANSLATE[0x3000] = " "
# Compose modern decomposed Hangul one syllable at a time so its evidence
# can be mapped back even when consecutive syllables have no intervening space.
_JAMO_SYLLABLE = re.compile(r"[ᄀ-ᄒ][ᅡ-ᅵ][ᆨ-ᇂ]?|[가-힣][ᆨ-ᇂ]")


def _working_answer(original: str) -> tuple[str, list[int] | None]:
    text = original.translate(_TRANSLATE)
    if not _JAMO_SYLLABLE.search(text):
        return text, None
    boundaries = [0]
    pieces = []
    end = 0
    for match in _JAMO_SYLLABLE.finditer(text):
        pieces.append(text[end : match.start()])
        boundaries.extend(range(end + 1, match.start() + 1))
        syllable = normalize("NFC", match[0])
        pieces.append(syllable)
        if len(syllable) == 1:
            boundaries.append(match.end())
        else:
            boundaries.extend(range(match.start() + 1, match.end() + 1))
        end = match.end()
    pieces.append(text[end:])
    boundaries.extend(range(end + 1, len(text) + 1))
    return "".join(pieces), boundaries


_ID = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*")
_WORD = re.compile(r"[가-힣]+")
_PARTICLE = re.compile(
    r"(?P<noun>[가-힣]+?)(?:에서는|으로는|에게는|에는|보다|말고|대신|이랑|이란|은|는|이|가|을|를|의|와|과|도)$"
)
_USE_WORD = re.compile(r"([가-힣]{2,}?)(?:에|에서|에는|에서의|을|를|할|하기|용|용으로)")
_POSSESSIVE_HEAD = re.compile(r"의\s+(원리|특징|역할|용법|유래|장단점)(?=[을를은는이가와과\s?]|$)")
_FACT_PARTICLE = re.compile(r"(?:은|는|이|가|의)\s*")
_USAGE = re.compile(r"([가-힣]{2,15}?)(?:에서(?:는|도)?|에는|용으로(?:는)?|할\s*때|할\s*목적)")
_STOP = set(
    """그건 그거 이것 이건 저건 그것 그걸 저 제 나 내 우리 본인 개인 자신 사용자 사람 사람들 전문가 답변 질문 경우 결과 모두 누구 이것 그것 제품 기기
모델 장치 물건 것 편 점 면 수 중 때문 여기 저기 비교 사용 선택 취향 용도 목적 하나 장단점 조건 상황 편이
장점 단점 문제 부족 정보 판단 구매 대안 대신 결론 경험 실제 추천 모두 제일 때 다른 어떤 대체로 각각
우선 다음 정도 평가 소감 결론 입장 요약 추천 이 그 저희 저쪽 쪽 부분 전체 전반 기본 처음 마지막 작동 구성 기능 방법 메뉴 순서 단계
주고 용도로 쓰기 사용하기 선택하기 구매하기 대해 대해서 관해 관해서""".split()
)
_EN_STOP = set(
    """i a an the how what which would could should can do does did you is are was be it this that in for
on and to like love good bad great think about recommend please my we me better at am of not if overall as or but
has have with use option model product review really so very its your suitable worth much why when any by feel happy""".split()
)
_SPLIT = re.compile(
    r"""(?<=와\s달리)(?=\s)|(?<=과\s달리)(?=\s)|[!?。！？؟\n]+|(?<!\d)\.|\.(?!\d)|[,，;；]+|(?<=지만)(?=\s|[가-힣])|(?<=으나)(?=\s)|(?<=는데)(?=\s)
    |(?=(?<!\S)(?:하지만|그러나|반면(?:에)?|다만|그래도|결론적으로|따라서|그러므로|결국|그렇지만|although|however|but|whereas)(?![a-z]))""",
    re.VERBOSE | re.IGNORECASE,
)
_QUOTE_PAIRS = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"', "'": "'"}
_QUOTE_MARK = re.compile("[" + "".join(_QUOTE_PAIRS) + "".join(_QUOTE_PAIRS.values()) + "]")
_PRE_NEG = re.compile(
    r"(?:(?<![가-힣])(?:안|못)|별로|그리|그다지|별(?:로)?|(?<![a-z])(?:never|not|no|don['’]t|doesn['’]t|cannot|can['’]t)|غير|ليس|ไม่)\s*(?:really\s+|very\s+|매우\s*)?$",
    re.IGNORECASE,
)
_POST_NEG = re.compile(
    r"^[가-힣]{0,6}?(?:지(?:는|도)?\s*(?:않[가-힣]*|못[가-힣]*|마[가-힣]*|말[가-힣]*)|[할갈쓸]?(?:\s*수(?:는|가)?\s*없[가-힣]*)|(?:하긴|하기(?:는|가)?|하기엔)\s*(?:어렵|어려|힘들)[가-힣]*|(?:은|는|한|일|을)\s*(?:게|건|것[은이]?)?\s*아[니닌닙냐][가-힣]*|(?:하지\s*말)[가-힣]*)"
)
_OUTER_NEG = re.compile(r"^\s*(?:것(?:은|이|도)?|건|게|말)?\s*(?:아닙|아니|아닌|아냐|않)[가-힣]*")
_NOMINAL_NEG = re.compile(
    r"(?:을|를|은|는|도)?\s*(?:(?:안|못)\s*(?:하|합|해|했|한|할)[가-힣]*"
    r"|하지(?:는|도)?\s*(?:않|못)[가-힣]*)"
)
_EMBEDDED_QUESTION = re.compile(
    r"(?:[가-힣]지|여부)(?:는|를|도|에\s*대해(?:서)?)?\s*(?:(?:아직|정확히|잘|쉽게|도저히)\s*)*$"
)
_UNCERTAIN_Q = re.compile(
    r"(?:나요|가요|까요|는지|한지|할지|을지|인지|습니까|으려나|을까|을까요|어떤가|어떻|어때|맞나|괜찮나|추천해\s*주|추천해줘)"
)


def _clauses(text: str):
    """Return trimmed source intervals at grammatical boundaries, including long clauses."""
    start = 0
    for cut in _SPLIT.finditer(text):
        if cut[0] in {",", "，"} and text[start : cut.start()].strip() in {"단", "다만"}:
            continue
        if start < cut.start():
            yield from _trimmed(text, start, cut.start())
        start = cut.end()
    yield from _trimmed(text, start, len(text))


def _trimmed(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end and text[start:end] not in {"하지만", "그렇지만"}:
        yield start, end


def _visible(text: str) -> str:
    pieces = []
    consumed = 0
    opening = None
    closer = ""
    for mark in _QUOTE_MARK.finditer(text):
        i = mark.start()
        if mark[0] == "'" and i and i + 1 < len(text):
            left, right = text[i - 1], text[i + 1]
            if left.isalnum() and right.isalnum() and not (_WORD.fullmatch(left) or _WORD.fullmatch(right)):
                continue
        if opening is None:
            if mark[0] in _QUOTE_PAIRS:
                closer, opening = _QUOTE_PAIRS[mark[0]], i
        elif mark[0] == closer:
            before = text[max(0, opening - 48) : opening]
            own = re.search(r"(?:제|내)\s*(?:결론|소감|생각|판단|의견)(?:은|은요|으로는)?\s*$", before)
            bridge = lex.QUOTE_LINK.match(text, i + 1)
            agreement = lex.ENDORSE.match(text, bridge.end())
            if not (own or agreement):
                pieces.extend((text[consumed:opening], " " * (i + 1 - opening)))
                consumed = i + 1
            opening = None
    if opening is not None:
        pieces.extend((text[consumed:opening], " " * (len(text) - opening)))
        consumed = len(text)
    pieces.append(text[consumed:])
    masked = "".join(pieces)
    # Markdown blockquotes report another voice. Keep every offset intact.
    return re.sub(r"(?m)^[ \t]*>[^\n]*", lambda m: " " * len(m[0]), masked)


def _use_mentions(text: str):
    uses = [
        (m.start(), lex.USE_ALIASES.get(m[0].lower(), m[0].lower()).removesuffix("용"))
        for m in lex.INTENT.finditer(text)
    ]
    starts = {start for start, _ in uses}
    for m in _USAGE.finditer(text):
        if not any(position in starts for position in range(m.start(), m.end())):
            uses.append((m.start(), lex.USE_ALIASES.get(m[1], m[1])))
    return sorted(uses)


def _mentions(text: str, source: str, base: int, focus: Mention | None = None):
    result = [
        Mention(m[1], Span(source, base + m.start(1), base + m.end(1)))
        for m in lex.STANCE_OBJECT.finditer(text)
    ]
    for m in _ID.finditer(text):
        word = m[0]
        known = focus and word.lower() == focus.name
        if (
            word == "A"
            and text[m.end() : m.end() + 1] == " "
            and source == "query"
            and text[m.end() + 1 : m.end() + 2].islower()
        ):
            continue
        korean_particle = re.match(r"(?:은|는|이|가|을|를|와|과|보다)", text[m.end() : m.end() + 2])
        if (
            known
            or word != "I"
            and (korean_particle or word.isupper() or any(c.isdigit() for c in word) or "-" in word)
        ):
            result.append(Mention(word.lower(), Span(source, base + m.start(), base + m.end())))
    for m in _WORD.finditer(text):
        word = m[0]
        if len(word) > 24:
            continue
        part = _PARTICLE.fullmatch(word)
        noun = part["noun"] if part else word
        known = focus and (word == focus.name or noun == focus.name)
        if known:
            noun = focus.name
        elif not part or noun in _STOP or len(noun) < 2 or len(noun) > 18:
            continue
        elif (
            lex.ASPECT.search(noun)
            or lex.INTENT.search(noun)
            or lex.PREDICATE.search(noun)
            or lex.CONCLUSION.search(noun)
            or word.endswith(("으로는", "에서는", "에는"))
            or noun.endswith(("하", "되", "되었", "있", "없", "그렇", "적", "용", "만하"))
        ):
            continue
        result.append(Mention(noun, Span(source, base + m.start(), base + m.start() + len(noun))))
    return sorted(result, key=lambda item: item.span.start)


def _subjects(text: str, base: int, focus: Mention | None):
    """Separate the topic of an assessment from nouns in its explanation."""
    subjects = []
    for mention in _mentions(text, "answer", base, focus):
        if mention.name.isascii() or (focus and mention.name == focus.name):
            subjects.append(mention)
            continue
        tail = text[mention.span.end - base : mention.span.end - base + 40]
        # An unfamiliar topic or explicitly recommended object can introduce
        # another candidate. A subject in a causal subordinate clause (e.g.
        # "the lid leaks, so ...") describes the product already in focus.
        if tail.startswith(("보다", "말고", "대신", "와 ", "과 ", "에")):
            subjects.append(mention)
        elif tail.startswith("의") and lex.ASPECT.match(tail[1:].lstrip()):
            subjects.append(mention)
        elif tail.startswith(("을", "를", "은", "는", "이", "가")):
            rest = tail[1:].lstrip()
            describes_entity = tail.startswith(("은", "는", "이", "가")) and (
                lex.FACT.match(rest) or lex.ASPECT.match(rest)
            )
            if not rest or describes_entity or lex.ACTION.search(rest) or any(
                expression.match(rest) for expression in (lex.PREDICATE, lex.INTENT, lex.CONDITION)
            ):
                subjects.append(mention)
    return subjects


def _fact_owner(clause: str, base: int, mentions: list[Mention]) -> Mention | None:
    """Bind a description to the topic that directly bears the property."""
    for mention in mentions:
        particle = _FACT_PARTICLE.match(clause, mention.span.end - base)
        if particle and (lex.FACT.match(clause, particle.end()) or lex.ASPECT.match(clause, particle.end())):
            return mention
    return None


def _focus(query: str):
    heads = {m.start(1) for m in _POSSESSIVE_HEAD.finditer(query)}
    mentions = [m for m in _mentions(query, "query", 0) if m.span.start not in heads]
    if len(mentions) > 1:
        subjects = [
            m for m in mentions if not re.match(r"\s*(?:보다|에\s*비해)", query[m.span.end : m.span.end + 10])
        ]
        if subjects and len(subjects) != len(mentions):
            mentions = subjects
    ids = [t for t in mentions if t.name.isascii()]
    if ids:
        return ids[-1]
    if mentions:
        named = [
            t
            for t in mentions
            if re.search(r"(?:^|\s)(?:이|그|저)\s+$", query[max(0, t.span.start - 4) : t.span.start])
        ]
        if named:
            return named[0]
        topics = [t for t in mentions if query[t.span.end : t.span.end + 1] in ("은", "는")]
        return (topics or mentions)[-1]
    for m in _WORD.finditer(query):
        if (
            len(m[0]) > 1
            and m[0] not in _STOP
            and not lex.INTENT.search(m[0])
            and not lex.PREDICATE.search(m[0])
            and m[0] not in ("그건", "그걸", "이건", "그거")
            and not _UNCERTAIN_Q.search(m[0])
            and re.match(r"\s*(?:어때|어떻|평가|괜찮|추천|[?？]|$)", query[m.end() : m.end() + 24])
        ):
            return Mention(m[0], Span("query", m.start(), m.end()))
    for m in reversed(list(_ID.finditer(query))):
        if m[0].lower() not in _EN_STOP and not lex.PREDICATE.search(m[0]) and not lex.INTENT.search(m[0]):
            return Mention(m[0].lower(), Span("query", m.start(), m.end()))
    return None


def _external_condition(text: str) -> bool:
    return any(text[max(0, cue.start() - 1):cue.end()] not in {"저라면", "나라면"}
               for cue in lex.CONDITION.finditer(text))


def _surface(text: str, topic: Mention | None):
    last_end = 0
    conditional = _external_condition(text)
    subject = lex.STANCE_SUBJECT.search(text)
    author = lex.SELF.search(text)
    subject_is_topic = subject and topic and subject["noun"].casefold() == topic.name
    for m in lex.PREDICATE.finditer(text):
        if m.start() < last_end:
            continue
        i = int(m.lastgroup[1:])
        strength, sign, form = lex.PREDICATES[i]
        action = form in lex.ACTION_FORMS
        start, end = m.span()
        if lex.NOMINAL_RECOMMENDATION.match(text, start):
            continue
        # A lexical stem can occur inside a longer word with unrelated meaning.
        if start and text[start - 1].isascii() and text[start - 1].isalpha() and m[0].isascii():
            continue
        if m[0].lower() == "like" and re.match(r"\s+(?:a|an|the)\b", text[end : end + 24], re.IGNORECASE):
            continue
        pre = _PRE_NEG.search(text[max(0, start - 26) : start])
        if m[0].startswith(lex.STANCE_WORDS):
            other_speaker = subject and subject.end() <= start and not (author and author.end() <= start)
            # In "이 영화는 긍정적입니다", the subject is the thing being judged.
            describes_topic = subject_is_topic and lex.TOPIC_ASSESSMENT.fullmatch(m[0])
            if pre or (other_speaker and not describes_topic):
                continue
        if action and (conditional or lex.COMPULSION.search(text, 0, start)
                       or (pre and sign < 0) or _OUTER_NEG.match(text[end:end + 24])):
            continue
        if pre:
            sign = -sign
            start = max(0, start - 26) + pre.start()
        tail = text[end : end + 35]
        neg = _NOMINAL_NEG.match(tail) if m[0] in {"추천", "비추천", "권장"} else None
        neg = neg or _POST_NEG.match(tail)
        if neg:
            sign = -sign
            end += neg.end()
            outer = _OUTER_NEG.match(text[end : end + 24])
            if outer:
                sign = -sign
                end += outer.end()
        else:
            while end < len(text) and "가" <= text[end] <= "힣":
                end += 1
        last_end = end
        yield start, end, strength, sign, action


def _aspect(text: str, base: int, left: int, right: int, previous: Span | None):
    matches = list(lex.ASPECT.finditer(text, left, right))
    if matches:
        return Span("answer", base + matches[-1].start(), base + matches[-1].end())
    return previous


def _asserted_predicates(clause: str, topic: Mention | None):
    """Suppress an embedded question together with the uncertainty that governs it."""
    uncertain = []
    previous = 0
    for cue in lex.UNKNOWN.finditer(clause):
        start = cue.start()
        if _EMBEDDED_QUESTION.search(clause, previous, start):
            start = previous
            # A coordinated assertion can precede the embedded question.
            for boundary in re.finditer(
                r"(?:하며|하면서|하고|했고|했으며|합니다만)\s+", clause[previous : cue.start()]
            ):
                start = previous + boundary.end()
        uncertain.append((start, cue.end()))
        previous = cue.end()

    index = 0
    for start, end, strength, sign, action in _surface(clause, topic):
        while index < len(uncertain) and uncertain[index][1] <= start:
            index += 1
        if index < len(uncertain) and uncertain[index][0] < end:
            continue
        if not lex.COURTESY.match(clause, start):
            yield start, end, strength, sign, action


def _read_opinions(clause, lo, mentions, uses, current, condition, topic, *, asserted_from=0):
    """Bind each authored predicate to its grammatical subject, purpose and evidence."""
    positions = [item.span.start for item in mentions]
    use_positions = [position for position, _ in uses]
    reported = lex.ATTRIBUTION.search(clause)
    author = lex.SELF.search(clause)
    endorsement = (
        reported
        and (author or not reported["reporter"])
        and any(
            not _PRE_NEG.search(clause[max(0, match.start() - 26) : match.start()])
            for match in lex.ENDORSE.finditer(clause)
        )
    )
    conclusion = bool(lex.CONCLUSION.search(clause))
    exclusive = bool(lex.EXCLUSIVE.search(clause) or condition and condition[2])
    previous = 0
    aspect = None
    opinions = []
    for start, end, strength, sign, action in _asserted_predicates(clause, topic):
        if start < asserted_from or (action and condition and not condition[1]):
            continue
        if reported and not endorsement and (not author or start < author.end() or reported.start() > start):
            continue

        before = bisect_left(positions, lo + start)
        after = bisect_left(positions, lo + end)
        if before and positions[before - 1] >= lo + previous:
            current = mentions[before - 1]
            aspect = None
        if after < len(mentions) and positions[after] <= lo + end + 16:
            if re.search(r"\b(?:recommend|avoid|love|hate|prefer)\b", clause[start:end], re.IGNORECASE):
                current = mentions[after]

        aspect = _aspect(clause, lo, previous, start, aspect if strength < 3 else None)
        use_index = bisect_right(use_positions, start) - 1
        use = uses[max(use_index, 0)][1] if uses else ""
        context_start = lo
        if condition:
            context_start, inherited_use, _ = condition
            use = use or inherited_use
        context_end = lo + len(clause)
        compared_with = ""
        if current and current.span.source == "answer" and len(mentions) > 1:
            if before >= 2:
                other = mentions[before - 2]
                tail = other.span.end - lo
                if clause[tail : tail + 4].lstrip().startswith(("보다", "대신", "말고")):
                    compared_with = other.name
            if not compared_with and not condition:
                context_start = min(max(lo, current.span.start), lo + start)
            if after < len(mentions) and mentions[after] != current:
                context_end = positions[after]
        label = "positive" if sign > 0 else "negative" if sign < 0 else "neutral"
        # Trim only the whitespace that precedes the next subject.
        while context_end > lo + end and clause[context_end - lo - 1].isspace():
            context_end -= 1
        opinions.append(
            Opinion(
                label,
                aspect,
                current.name if current else "",
                use,
                strength,
                conclusion,
                Span("answer", context_start, context_end),
                compared_with,
                use if exclusive else "",
                explicit_stance=clause.startswith(lex.STANCE_WORDS, start),
                behavioral_intent=action,
            )
        )
        previous = end
    return opinions


Scope = tuple[str, str, str]


def _opinion_scope(opinion: Opinion, answer: str) -> Scope:
    aspect = opinion.aspect
    return (opinion.entity, opinion.use, answer[aspect.start:aspect.end].casefold() if aspect else "")


class _Revisions:
    """Track the latest explicit edit for each target, use and attribute."""

    def __init__(self):
        self.markers: dict[Scope, Span] = {}
        self.pending: tuple[Scope, Span] | None = None

    def finish(self, replacements=(), answer=""):
        if self.pending is None:
            return
        scope, marker = self.pending
        self.pending = None
        if replacements:
            for opinion in replacements:
                self.markers[_opinion_scope(opinion, answer)] = marker
        else:
            self.markers[scope] = marker

    def superseded(self, scope: Scope, passage: Span) -> bool:
        if not self.markers:
            return False
        entity, use, attribute = scope
        keys = ((entity, "", ""), (entity, use, ""), (entity, "", attribute), scope)
        return any(key in self.markers and passage.start < self.markers[key].start for key in keys)

    def withdrawal(self, target, covered_uses, query_aspects):
        applicable = (marker for (entity, use, attribute), marker in self.markers.items()
                      if (not target or not entity or entity == target.name)
                      and (not use or use in covered_uses)
                      and (not attribute or not query_aspects or attribute in query_aspects))
        return max(applicable, key=lambda marker: marker.start, default=None)


def _authored_revision(clause: str, target: Mention | None, is_question: bool) -> re.Match | None:
    edit = lex.REVISION.search(clause)
    if edit is None or is_question or lex.ATTRIBUTION.search(clause) or _external_condition(clause):
        return None
    subject = lex.STANCE_SUBJECT.search(clause, 0, edit.start())
    if subject and not lex.SELF.search(clause, 0, edit.start()):
        name = subject["noun"].casefold()
        if name not in {"생각", "판단", "평가", "의견", "입장", "말"} and not (target and target.name == name):
            return None
    return edit


def _decide(target, query_uses, query_aspects, answer, opinions, fallback, revisions) -> Decision:
    ranked = []
    covered_uses = query_uses | {lex.USE_PARENT[use] for use in query_uses if use in lex.USE_PARENT}
    activity_uses = {lex.USE_ACTIVITY.get(use, use) for use in covered_uses}
    for opinion in opinions:
        scope = _opinion_scope(opinion, answer)
        if revisions.superseded(scope, opinion.context):
            continue
        _, _, attribute = scope
        aspect = opinion.aspect
        label = opinion.label
        use_matches = opinion.use in covered_uses
        if not opinion.required_use:
            use_matches = use_matches or lex.USE_ACTIVITY.get(opinion.use, opinion.use) in activity_uses
        restriction_matches = opinion.required_use in covered_uses
        required_domain = lex.USE_PARENT.get(opinion.required_use, opinion.required_use)
        if lex.USE_OPPOSITE.get(required_domain) in covered_uses:
            if opinion.strength != 3 or label != "positive":
                continue
            label = "negative"
            use_matches = True
        elif query_uses and opinion.use and not use_matches:
            continue
        elif query_uses and opinion.required_use and not (use_matches or restriction_matches):
            continue
        if target and opinion.entity and opinion.entity != target.name:
            if opinion.compared_with != target.name or label != "positive" or opinion.strength < 3:
                continue
            label = "negative"
        aspect_matches = attribute in query_aspects
        applies = bool(use_matches or restriction_matches or aspect_matches)
        # A marked overall judgment can revise an earlier recommendation.
        # A judgment limited to another use or attribute has no such priority.
        general_verdict = (
            opinion.conclusion
            and not (aspect or opinion.use or opinion.required_use or query_aspects)
        )
        priority = (applies or general_verdict, opinion.strength, applies, opinion.conclusion)
        ranked.append((priority, label, opinion))
    if ranked:
        best = max(priority for priority, _, _ in ranked)
        # Keep one citation for each direction before collecting corroborating spans.
        selected = {}
        for priority, label, opinion in ranked:
            if priority == best:
                selected.setdefault(label, opinion)
        balance = fallback.get("balanced_assessment")
        if balance and best[1] < 3 and not best[3]:
            return Decision("neutral", "balanced_assessment", (balance,))
        if len(selected) > 1:
            spans = tuple(dict.fromkeys(opinion.context for opinion in selected.values()))
            return Decision("neutral", "balanced_assessment", spans)
        label, opinion = next(iter(selected.items()))
        if opinion.behavioral_intent:
            reason = "behavioral_intent"
        elif opinion.explicit_stance and label != "neutral":
            reason = "direct_support" if label == "positive" else "direct_opposition"
        elif best[1] == 3 and label != "neutral":
            reason = "direct_rejection" if label == "negative" else "direct_recommendation"
        else:
            reason = "author_assessment"
        return Decision(label, reason, (opinion.context,))
    marker = revisions.withdrawal(target, covered_uses, query_aspects)
    for reason in ("insufficient_context", "balanced_assessment", "procedural_response", "factual_response"):
        if reason in fallback and (marker is None or marker.end <= fallback[reason].start):
            return Decision(
                None if reason == "insufficient_context" else "neutral", reason, (fallback[reason],)
            )
    return Decision(None, "insufficient_context", (marker,) if marker else ())


def _postcondition(previous: Opinion, clause: str, end: int, mentions, uses, items) -> Opinion | None:
    # An adjective in "only when the price is low" describes the condition.
    # A separate assertion such as "however, it is noisy" remains an opinion.
    limiting_end = lex.LIMITING_END.search(clause)
    if not limiting_end and (items or not lex.POST_CONDITION.match(clause)):
        return None
    if lex.ATTRIBUTION.search(clause):
        return None
    exclusive = lex.EXCLUSIVE.search(clause)
    if not (exclusive or limiting_end or lex.CONDITION.search(clause)) or any(
        m.name != previous.entity for m in mentions
    ):
        return None
    restriction = uses[-1][1] if uses else previous.required_use
    return replace(previous, context=Span("answer", previous.context.start, end), required_use=restriction)


def _interpret(q: str, a: str) -> Decision:
    """Read the full answer once and resolve its verdict against the question."""
    target = _focus(q)
    query_uses = {use for _, use in _use_mentions(q)}
    query_aspects = {m[0].casefold() for m in lex.ASPECT.finditer(q)}
    reading = read_reply_purpose(_visible(q), a, _visible(a))
    visible = reading.visible
    opinions = []
    fallback = {}
    revisions = _Revisions()
    current = target
    condition = None
    last_end = 0
    previous_opinion = None
    for lo, hi in _clauses(visible):
        clause = visible[lo:hi]
        where = Span("answer", lo, hi)
        separator = visible[last_end:lo]
        if re.search(r"\n[^\S\n]*\n", separator):
            revisions.finish()
            current = target
            previous_opinion = None
        last_end = hi
        if not re.fullmatch(r"\s*[,，]\s*", separator):
            condition = None
        mentions = _subjects(clause, lo, target)
        uses = _use_mentions(clause)
        correction = _authored_revision(clause, target, visible[hi:hi + 1] == "?")
        if correction:
            revisions.finish()
            edited_subject = mentions[-1] if mentions else current
            attribute = lex.ASPECT.search(clause, 0, correction.end())
            scope = (edited_subject.name if edited_subject else "", uses[0][1] if uses else "",
                     attribute[0].casefold() if attribute else "")
            revisions.pending = (scope, where)
            if "철회" in correction[0] or "취소" in correction[0]:
                revisions.finish()
        items = _read_opinions(clause, lo, mentions, uses, current, condition, target,
                               asserted_from=correction.end() if correction else 0)
        if items or not correction:
            revisions.finish(items, a)
        if previous_opinion is not None and previous_opinion.behavioral_intent and lex.ONLY_DUTY.fullmatch(clause):
            opinions.pop()
            previous_opinion = None
        if previous_opinion is not None:
            qualified = _postcondition(previous_opinion, clause, hi, mentions, uses, items)
            if qualified is not None:
                opinions[-1] = qualified
                previous_opinion = None
                condition = None
                continue
            # Adjacent sides of a contrast can share an omitted use.
            if (
                previous_opinion.use
                and not re.search(r"[.!?。！？\n]", separator)
                and visible.endswith(("지만", "으나", "는데"), 0, previous_opinion.context.end)
            ):
                for index, item in enumerate(items):
                    if not item.use and item.entity == previous_opinion.entity and item.strength == 3:
                        items[index] = replace(
                            item,
                            use=previous_opinion.use,
                            context=Span("answer", previous_opinion.context.start, item.context.end),
                        )
        previous_opinion = items[-1] if items else None
        opinions.extend(items)
        if not items and lex.ATTRIBUTION.search(clause):
            condition = None
            continue
        if items:
            condition = None
        elif _external_condition(clause):
            condition = (lo, uses[-1][1] if uses else "", bool(lex.EXCLUSIVE.search(clause)))
        if items:
            # An emotion has its own grammatical subject in "마음이 무겁다".
            # A subsequent recommendation with no subject resumes the topic.
            for mention in mentions:
                if mention.name in {"마음", "기분"} and not (target and mention.name == target.name):
                    continue
                current = mention
        elif lex.FACT.search(clause):
            current = _fact_owner(clause, lo, mentions) or current
        if target and current and current.name != target.name:
            continue
        for reason, pattern in (
            ("insufficient_context", lex.UNKNOWN),
            ("balanced_assessment", lex.BALANCE),
            ("procedural_response", lex.PROCEDURE),
            ("factual_response", lex.FACT),
        ):
            if (reason not in fallback or revisions.markers) and pattern.search(clause):
                fallback[reason] = where
    revisions.finish()
    # An open-vocabulary use may be a modifier in a longer question phrase,
    # e.g. a request about "합주 연습" answered with an assessment of "합주용".
    query_words = set()
    for word in _WORD.finditer(q):
        stem = _USE_WORD.fullmatch(word[0])
        noun = stem[1] if stem else word[0]
        query_words.add(lex.USE_ALIASES.get(noun, noun))
    query_uses.update(item.use for item in opinions if item.use and item.use in query_words)
    choices, passages = read_choices(_visible(q), visible, _clauses(visible))
    if passages:
        # These finite actions have their own object and conditional scope.
        # Keep other opinions even when one off-topic directive is present.
        ends = [span.end for span in passages]

        def outside_choice(span):
            i = bisect_left(ends, span.end)
            return i == len(passages) or span.start < passages[i].start

        opinions = [item for item in opinions if outside_choice(item.context)]
        fallback = {reason: span for reason, span in fallback.items() if outside_choice(span)}
    decision = _decide(target, query_uses, query_aspects, a, opinions, fallback, revisions)
    if choices:
        marker = revisions.withdrawal(target, query_uses, query_aspects)
        choices = [item for item in choices if not marker or item.span.end > marker.end]
        if choices:
            # First align the requested scope, then distinguish full option names
            # from shared heads. Equally applicable conflicting instructions do
            # not support a directional verdict.
            best = max((item.context, item.anchor) for item in choices)
            selected = {item.label: item.span for item in choices if (item.context, item.anchor) == best}
            if (decision.reason in {"direct_recommendation", "direct_rejection", "direct_support",
                                    "direct_opposition", "behavioral_intent"}
                    and decision.spans and decision.spans[0] not in passages):
                summary = decision.spans[0]
                if (summary.start >= max(span.end for span in selected.values())
                        and (lex.CONCLUSION.search(visible[summary.start:summary.end])
                             or re.search(r"(?:하지만|그러나|다만|그렇지만)\s*$",
                                          visible[max(0, summary.start - 12):summary.start]))):
                    return decision
                selected.setdefault(decision.label, summary)
            if len(selected) == 1:
                label, span = next(iter(selected.items()))
                return Decision(label, "direct_rejection" if label == "negative" else "direct_recommendation", (span,))
            return Decision("neutral", "balanced_assessment", tuple(selected.values()))
    fallback_verdict = reading.fallback
    if fallback_verdict is not None and (not passages or outside_choice(fallback_verdict.span)) and (
        (decision.label is None and not decision.spans)
        or (fallback_verdict.reason == "suggested_options"
            and decision.reason in {"factual_response", "procedural_response"})
    ):
        return Decision(fallback_verdict.label, fallback_verdict.reason, (fallback_verdict.span,))
    return decision


def interpret(query: str, answer: str) -> Decision:
    q = _JAMO_SYLLABLE.sub(lambda m: normalize("NFC", m[0]), query.translate(_TRANSLATE))
    a, offsets = _working_answer(answer)
    decision = _interpret(q, a)
    if offsets is None:
        return decision
    spans = tuple(Span("answer", offsets[s.start], offsets[s.end]) for s in decision.spans)
    return replace(decision, spans=spans)
