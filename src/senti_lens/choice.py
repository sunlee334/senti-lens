"""Resolve finite Korean advice about selecting, using, or excluding an option."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import rules_lexicon as lex
from .data import Span

# Require a complete directive or commitment. A plan, possibility, or a
# description of what another person did is insufficient.
_USE = r"선택하|택하|채택하|포함하|사용하|이용하|예약하|진열하|배치하|넣|쓰|꺼내|맡기|두|놓"
_DROP = r"제외하|배제하|빼"
_VERB = re.compile(
    rf"(?<![가-힣])(?:(?P<verb>{_USE}|{_DROP})(?P<form>세요|으세요|겠습니다|겠어요|"
    r"었으면\s*합니다|지\s*마세요|지\s*않겠습니다)|"
    r"(?P<go>갑니다)|(?P<reject>(?:추천하|권하)고\s*싶지\s*않(?:습니다|아요|다)))\s*$"
)
_NEGATIVE = re.compile(rf"^(?:{_DROP})$")
_WORD = re.compile(r"[가-힣]+|[A-Za-z0-9][A-Za-z0-9_-]*")
_CASE = re.compile(r"(?:에서는|에는|에서|에야|으로는|으로|로는|로|에게|까지|부터|[을를은는이가에의도])$")
_ROLE = re.compile(r"(?<![가-힣A-Za-z0-9_-])(?P<head>[가-힣A-Za-z0-9_-]+?)(?P<case>에서는|에서|에게|에는|으로|[을를은는이에가로])(?=\s|$)")
_RELATIVE = {"다른", "딴"}
_DEICTIC = {"그", "이", "저", "해당"}
_SELF = re.compile(r"(?<![가-힣])(?:저라면|나라면|저는|나는|제가|내가)(?![가-힣])")
_ANAPHOR = re.compile(r"(?:거기|그곳|그걸|그것|그대로)")
_PROCEDURE = re.compile(r"(?:어떻게(?!\s*(?:생각|평가))|(?:하는|쓰는|하는지)\s*방법|순서|절차|몇\s*시|무엇|몇\s*개)")
_PROPOSAL = re.compile(r"까(?:요)?|어때|어떤가|어떨|괜찮|(?:반대|찬성|추천)해|자는\s*쪽|[어아여려]도\s*된|"
                       r"(?:려는데|을\s*건데)")
_CONDITION = re.compile(r"(?<![가-힣])[^\s,]*(?:다면|라면|으면|이면|(?<!이)면)(?=[\s,，])|때는(?=\s)|에는(?=\s)")
_INFLECTION = re.compile(r"(?:한다면|하다면|다면|으면|라면|이면|면)$")
_ROLE_CONDITION = re.compile(r"(?:제가|내가)\s+\S+(?:라면|이면)$|(?:저라면|나라면)$")
_IGNORE = {"이", "그", "저", "제", "내", "것", "이번", "거기", "다른", "딴", "후보", "옆", "때"}


def _tokens(text: str) -> set[str]:
    words = {_CASE.sub("", m[0].casefold()) for m in _WORD.finditer(text)}
    return words - _IGNORE - {""}


@dataclass(frozen=True)
class Choice:
    label: str
    span: Span
    anchor: int
    context: int


def _bare_modifier(word: str) -> bool:
    return bool(word and (word.endswith("은") or not _CASE.search(word))
                and not word.endswith(("면", "할", "할지", "세요", "니다", "에는")))


def _modifier(text: str, start: int) -> str:
    while start and text[start - 1].isspace():
        start -= 1
    end = start
    while start and not text[start - 1].isspace():
        start -= 1
    return text[start:end].casefold()


def _argument(modifiers, query_words, prefix, verb):
    """Align grammatical arguments, retaining modifiers of shared head nouns."""
    roles = list(_ROLE.finditer(prefix))
    eligible = [m for m in roles if m["head"] not in _IGNORE]
    # A leading explicit topic owns the instruction, even when another
    # argument (often the setting) happens to occur in the question.
    if (eligible and eligible[0].start() == 0 and eligible[0]["case"] in {"은", "는"}
            and eligible[0][0] not in {"같은", "다른", "어떤", "없는", "있는"}):
        topic = eligible[0]["head"]
        if topic not in {"저", "나", "이번", "그것"} and topic.casefold() not in query_words:
            return -1, False, 0
    if verb == "거절":
        eligible = [m for m in eligible if m["case"] in {"은", "는"}]
    else:
        objects = [m for m in eligible if m["case"] in {"을", "를"}]
        destinations = [m for m in eligible if m["case"] in {"으로", "로", "에", "에게"}]
        if destinations and verb in {"예약하", "맡기"}:
            eligible = destinations[-1:]
        elif objects:
            eligible = objects[-1:]
        elif eligible:
            eligible = eligible[-1:]
    for m in reversed(eligible):
        if m["head"].casefold() not in query_words:
            continue
        modifier = _modifier(prefix, m.start())
        relative = modifier in _RELATIVE
        query_modifiers = modifiers.get(m["head"].casefold(), ())
        exact = bool(modifier in query_modifiers and modifier not in _DEICTIC)
        if (query_modifiers and _bare_modifier(modifier)
                and not (exact or relative or modifier in _DEICTIC)):
            return -1, False, m.start()
        return 2 if exact else 1, relative, m.start()
    return 0, False, len(prefix)


def _condition_strength(prefix: str, boundary: int, words: set[str], constrained_query: bool) -> int | None:
    # Match the circumstance asserted by the question. Shared background nouns
    # inside an otherwise unrelated conditional cannot license the advice.
    score = 0
    for cue in _CONDITION.finditer(prefix):
        if cue.start() >= boundary or _ROLE_CONDITION.search(prefix[:cue.end()]):
            continue
        if cue[0].endswith("려면"):
            return None
        scope = prefix[:cue.end()]
        parts = scope.split()
        if constrained_query and cue[0].endswith("때는") and not _tokens(scope) <= words:
            return None
        first = _CASE.sub("", parts[0])
        predicate = _INFLECTION.sub("", parts[-1])
        marked = cue[0].endswith(("때는", "에는"))
        if marked and _CASE.sub("", parts[-1]) in _IGNORE:
            continue
        circumstance = bool(first in words and (
            marked or parts[0].endswith(("에야", "부터", "까지", "에서"))
            or (len(parts) > 2 and not re.search(r"[이가을를]$", parts[0]))
        ))
        shared = _tokens(scope) & words
        verb_shared = (len(predicate) >= 2 and any(word.startswith(predicate) for word in words))
        if cue[0].endswith(("이면", "라면")) and not verb_shared:
            return None
        if not (circumstance or verb_shared or (marked and shared)):
            return None
        score = max(score, len(shared) + int(verb_shared))
    return score


def read_choices(query: str, visible: str, clauses):
    """Return scoped choices and their source intervals for ordinary verdict ranking."""
    if not _PROPOSAL.search(query) or _PROCEDURE.search(query):
        return [], ()
    context_words = _tokens(query)
    constrained_query = bool(_CONDITION.search(query))
    # In "A와 B 중 A를 …", only the phrase following 중 names the proposal.
    proposal = re.split(r"(?<!\S)중(?:에서)?\s+", query)[-1]
    query_words = _tokens(proposal)
    modifiers: dict[str, set[str]] = {}
    for role in _ROLE.finditer(proposal):
        modifier = _modifier(proposal, role.start())
        if modifier not in _DEICTIC and _bare_modifier(modifier):
            modifiers.setdefault(role["head"].casefold(), set()).add(modifier)
    candidates = []
    passages = []
    previous = None
    for lo, hi in clauses:
        clause = visible[lo:hi]
        reported = False
        if previous:
            start, end = previous
            lead = visible[start:end]
            reported = bool(re.search(r"(?:의|가\s*남긴)\s*(?:지시|권고|안내|주문|요청|조언)(?:는|은|입니다|에)", lead)
                            and not re.search(r"(?:저|나)의|(?:제|내)\s", lead))
            if (visible[end:lo].strip() in {",", "，"}
                    and _INFLECTION.search(visible[start:end])):
                lo = start
                clause = visible[lo:hi]
        previous = (lo, hi)
        match = _VERB.search(clause)
        if (not match or lex.ATTRIBUTION.search(clause) or lex.COMPULSION.search(clause)
                or visible[hi:hi + 1] in {"?", "？"}):
            continue
        prefix = clause[:match.start()]
        actor = bool(_SELF.search(prefix))
        if match["go"] and not (actor and re.search(r"(?:으로|로)\s*$", prefix)
                                and re.search(r"(?:으로|로)\s*갈", query)):
            continue
        span = Span("answer", lo, hi)
        passages.append(span)
        if reported:
            continue
        verb = match["verb"] or ("거절" if match["reject"] else "")
        anchor, alternative, boundary = _argument(modifiers, query_words, prefix, verb)
        if anchor < 0:
            continue
        if not anchor and actor and _ANAPHOR.search(prefix) and verb and verb in query:
            anchor = 1
        # A directive with an omitted object can resume an explicitly proposed
        # act; require a shared argument or an adjacent affirmative/negative reply.
        if not anchor and (_tokens(prefix) & query_words) and (
            (match["form"] or "").startswith("지 ") or re.search(r"오히려|차라리", prefix)
        ):
            anchor = 1
        if not anchor:
            continue
        context = _condition_strength(prefix, boundary, context_words, constrained_query)
        if context is None:
            continue
        reject = bool(match["reject"] or _NEGATIVE.fullmatch(verb))
        if (match["form"] or "").startswith("지 "):
            reject = not reject
        if alternative:
            if reject:
                continue
            reject = True
        candidates.append(Choice("negative" if reject else "positive", span, anchor, context))
    return candidates, tuple(passages)
