"""Resolve finite advice about selecting, using, or excluding an option."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..data import Span
from . import lexicon as lex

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


# These clauses describe the writer's own completed choice. A decision to keep
# the status quo has a direction only when the question proposes a change or continuation.
_EN_ACTOR = r"(?:I|we)(?:['’](?:d|ll)|\s+(?:would|will))\s+"
_EN_REFUSE = r"(?:I|we)\s+(?:would\s+not|will\s+not|wouldn['’]t|won['’]t)\s+"
_KO_ACTOR = r"(?:(?:저라면|나라면|저는|나는|전|난|제가|내가|제\s*답은|내\s*답은)\s*)?"
_KEEP_KO = r"(?:(?:쓰|두|사용하)(?:겠(?:습니다|어요|다|어)|자는\s*쪽(?:이에요|입니다|이야))|(?:쓸|둘|사용할)래(?:요)?)"
_COMMITMENT = re.compile(
    rf"(?:(?:but|however|overall|ultimately|그래도|하지만|결국|결론적으로)\s+)?"
    rf"(?:(?P<decline>{_EN_ACTOR}(?:pass\s+on\s+(?:it|this(?:\s+one)?|that(?:\s+one)?)|give\s+it\s+a\s+miss|sit\s+this\s+one\s+out)"
    rf"|{_EN_REFUSE}(?:buy|try|choose|use|get|pick)\s+it(?:\s+again)?"
    rf"|{_KO_ACTOR}(?:이번(?:에는|엔)\s*)?(?:거를래(?:요)?|거르겠(?:습니다|어요|어)|넘길래(?:요)?|안\s*(?:살래|쓸래|할래)(?:요)?))"
    rf"|(?P<accept>{_EN_ACTOR}(?:go\s+(?:for|with)\s+it|(?:take|buy|choose|try)\s+(?:it|this\s+one))"
    rf"|{_KO_ACTOR}그렇게\s*(?:해\s*볼래(?:요)?|해\s*보겠(?:습니다|어요|어)|할래(?:요)?))"
    rf"|(?P<keep>{_EN_ACTOR}(?:keep|stick\s+with)\s+(?:the\s+one\s+I\s+(?:already\s+)?have|my\s+current\s+one)"
    rf"|{_KO_ACTOR}(?:그냥|그대로|원래대로)\s*{_KEEP_KO}))", re.I,
)
_NEW_CHOICE = re.compile(
    r"(?:붙일|덧댈|씌울|바꿀|갈아탈|새로\s*살|(?:교체|설치|도입|추가|업그레이드)할)"
    r"\s*(?:까|만할까|만한가|지\s*(?:고민|어떻))"
    r"|(?:붙이|덧대|씌우|바꾸|갈아타|새로\s*사|(?:교체|설치|도입|추가|업그레이드)하)"
    r"(?:는\s*(?:게|건|것이|것은|거)|면)\s*(?:어때|어떤|괜찮|좋|나을)"
    r"|\b(?:should|would|shall|could)\s+(?:I|we|you)\s+(?:switch|buy|replace|upgrade|install|add|apply)\b", re.I,
)
_KEEP_CHOICE = re.compile(r"(?:그대로|계속)\s*(?:쓸|쓰는|둘|두는|사용할|사용하는)|\b(?:keep\s+using|keep\s+my\s+current|continue\s+using|stick\s+with)\b", re.I)
_NEGATED_PROPOSAL = re.compile(r"지\s*(?:않|말)|(?<![가-힣])안\s+|\b(?:not|avoid)\b|n['’]t\b", re.I)


# A finite, first-person choice must resolve its object. An action on an
# explicitly named alternative cannot serve as a vote for the queried item.
_EN_WORDS = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.I)
_EN_FUNCTION = set("a an and are as at be by can could did do does for from how i in is it its my of on or our should so still than that the their these this those to us was we what when where which with would you your".split())
_EN_DIRECT = re.compile(
    rf"(?:(?:but|however|overall|personally|ultimately|these\s+days|nowadays|now|today|at\s+this\s+point)\s+)?"
    rf"(?:(?:with|for)\s+my\s+(?:own\s+)?money\s+)?(?:{_EN_ACTOR}|(?P<refusal>{_EN_REFUSE}))"
    r"(?:(?:happily|gladly|certainly|definitely|still)\s+)?"
    r"(?P<verb>pass\s+on|leave|keep|order|book|reserve|buy|choose|pick|get|watch|read|attend|visit|renew|use|stock|take|skip|drop|omit"
    r"|pay\s+for|spend\s+(?:my\s+)?(?:own\s+)?money\s+on|back|support)"
    r"\s+(?P<object>[\w'’ -]+)", re.I,
)
_EN_DIRECTIVE = re.compile(
    r"(?:(?:but|however|overall|so|still|please|now|today)\s+)?(?:go\s+ahead\s+and\s+)?"
    r"(?P<refusal>(?:do\s+not|don['’]t|never)\s+)?"
    r"(?P<verb>buy|purchase|choose|pick|get|order|leave|pass\s+on|book|reserve|renew|drop|skip)\s+(?P<object>[\w'’ -]+)", re.I,
)
_EN_EVALUATION = re.compile(
    r"\b(?:should|shall|would|recommend|worth|good\s+(?:for|as)|any\s+good|what\s+do\s+you\s+think|"
    r"is\s+(?:it|this|that)\s+(?:a\s+)?good|fare\s+as)\b", re.I,
)
_BOOKING = re.compile(r"\b(?:book|reserve|reservation|tickets?|room|hotel|class|course|tour|seat|table|trip|appointment)\b", re.I)
_SUBSCRIPTION = re.compile(r"\b(?:renew|subscribe|keep|subscription|membership|contract|plan|lease)\b", re.I)
_EN_USE = re.compile(r"\s+for\s+(?:my\s+|our\s+)?(?:rehearsals?|practice)$", re.I)
_EN_PRACTICE = re.compile(r"\b(?:rehearsals?|practice)\b", re.I)
_LEAVE_BEHIND = re.compile(r"\s+(?:out(?:\s+of\s+.+)?|on\s+the\s+(?:shelf|rack)|(?:at|in)\s+the\s+(?:store|shop))$")
_EN_VALUE = re.compile(
    r"(?:(?:but|overall|personally)\s+)?(?:I\s+(?P<doubt>don['’]t\s+|do\s+not\s+)?think\s+)?"
    r"(?P<object>[\w-]+(?:\s+[\w-]+){0,8}?)(?:['’]s|\s+is(?P<isnt>n['’]t)?|\s+are(?P<arent>n['’]t)?)"
    r"\s+(?P<not>not\s+)?(?:really\s+)?worth\s+(?:buying|getting|ordering)", re.I,
)
_EN_VOTE = re.compile(r"(?P<object>[\w'’-]+(?:\s+[\w'’-]+){0,11})\s+(?:gets?|has|have|wins?)\s+my\s+vote", re.I)
_EN_REFERENCE = re.compile(r"(?:(?:using|buying|ordering|keeping|stocking|choosing|taking|watching|reading|booking|renewing)\s+)?"
                           r"(?:it|them|(?:this|that)(?:\s+(?:one|option|version|proposal|plan|idea))?|"
                           r"(?:these|those)\s+ones)", re.I)
# Count nouns used in place of the option have to fit the question's
# domain. Ordering a serving again is a choice of food, not of a concert.
_TICKETED = re.compile(r"\b(?:show|screening|concert|performance|festival|flight|train|bus|ferry|cinema|theat(?:re|er)|stadium|match)\b", re.I)
_EN_UNITS = (
    (re.compile(r"(?:a|another|the same)\s+(?:slice|portion|serving|round)", re.I),
     re.compile(r"\b(?:food|dish|meal|menu|eat|taste|lunch|dinner|breakfast|canteen|restaurant|café|cafe|bakery|drink|bar)\b", re.I)),
    (re.compile(r"(?:a|another|the same)\s+(?:ticket|seat)", re.I), _TICKETED),
)
_EN_JOURNEY = re.compile(r"(?:this|that)\s+(?:trip|journey|sailing|ride|service)", re.I)
_EN_TRAVEL = re.compile(r"\b(?:trip|tour|route|cruise|voyage|ferry|sail(?:ing)?|flight|ride|train|bus|coach|commute)\b", re.I)
_LOGISTICS = re.compile(r"^\s*(?:when\b|where\b|what (?:time|date)\b|how (?:often|many|much|long|do|can|should|to)\b)|"
                        r"(?:언제|어디서|어디에|어느\s*곳|몇\s*(?:개|시)|얼마나|하는\s*방법)", re.I)
_PAST_ACTION = re.compile(r"^\s*did\s+(?:you|we)\s+(buy|book|use|try|renew|order|reserve)\b", re.I)
_EVENT = re.compile(
    r"(?:yes\s+|no\s+)?(?:i|we)\s+(?:(?:did(?:\s+not|n['’]t)?)(?:\s+(?P<base>buy|book|use|try|renew|order|reserve))?"
    r"|(?P<past>bought|booked|used|tried|renewed|ordered|reserved))"
    r"(?:\s+(?P<object>[\w'’ -]+))?", re.I,
)
_PAST_FORMS = dict(bought="buy", booked="book", used="use", tried="try", renewed="renew", ordered="order", reserved="reserve")
_KO_INTENT = re.compile(
    r"(?P<object>.*?)(?P<act>신청|구매|이용|사용|주문|구독|예약|재방문|재구매|재신청|채택|선택|관람|추천)"
    r"(?:할\s*(?:생각|예정|계획)(?:입니다|이에요|이다)|하겠(?:습니다|어요|다))$"
)
_KO_PURCHASE = re.compile(
    rf"{_KO_ACTOR}(?P<object>[\w-]+(?:\s+[\w-]+){{0,4}}?)(?:으로|로|을|를)\s*"
    r"(?P<neg>안\s*)?(?:살래(?:요)?|사겠(?:습니다|어요|다)|구매할래(?:요)?)"
)
_KO_SWITCH = re.compile(r"(?P<before>.*?)(?:다른|딴)\s*(?:걸|것을|것으로|거로|걸로|제품을|모델을|선택지를)\s*"
                        r"(?:고르|챙기|택하|쓰|사|이용하|사용하|선택하)겠(?:습니다|어요|다)$")
_KO_OTHER = re.compile(r"(?:(?:차라리|대신|그\s*대신)\s+)?(?:다른|딴)\s*(?:걸|것을|제품|모델|선택지)(?:을|를|은|는)?\s+")
_KO_COMPONENT = re.compile(r"(?:의|용)\s+([가-힣]{2,})(?:을|를|은|는)\s*$")
_BUY_QUERY = re.compile(r"살까|살\s*만|사도|사는\s*(?:게|건)|구매|구입|주문|\b(?:buy|purchase|order)\b", re.I)
_PASS = re.compile(rf"(?:{_EN_ACTOR}(?:pass|skip\s+it)|{_KO_ACTOR}(?:절대\s*)?안\s*(?:사요|살\s*(?:겁니다|거예요)))", re.I)
_KO_VOTE = re.compile(r"(?P<act>[가-힣]{2,12})(?:는|하는)\s*(?:쪽|안|방안)(?:에|에는)\s*"
                      r"(?P<vote>찬성|반대)(?:합니다|해요|한다)$")
_KO_FOREIGN = re.compile(r"(?:친구|이웃|동료|사람들|가족|그녀|그|사용자|담당자|직원|고객|관객)(?:은|는|가|이|도)\s+")
_KO_REPORT = re.compile(r"(?:중이|할지|다[면고]|라면|[으이]면|기만\s*하면|해야만)|(?:하고|해서)\s*싶")
_QUERY_CHOICE = re.compile(r"(?:어때|어땠|어떤|어떻|어떨|괜찮|추천|만한|만할|을까|할까|갈까|실\s*건가|"
                           r"(?:실|을|갈|볼|쓸|들|할)\s*(?:건가|생각|예정)|찬성|반대)", re.I)


def _english_object(query: str, obj: str, repeat: bool) -> bool:
    if _EN_REFERENCE.fullmatch(obj) or (_EN_JOURNEY.fullmatch(obj) and _EN_TRAVEL.search(query)):
        return True
    if repeat and any(unit.fullmatch(obj) and domain.search(query) for unit, domain in _EN_UNITS):
        return True
    words = _EN_WORDS.findall(obj.casefold())
    if not words:
        return False
    # Bind both the head and its modifiers. "The other red jacket" and
    # "the green jacket" are not the same option as "the red jacket".
    content = set(words) - _EN_FUNCTION
    requested = re.split(r"\b(?:compared (?:with|to)|instead of|rather than|versus|vs\.?)\b", query.casefold(), maxsplit=1)[0]
    return bool(content and content <= set(_EN_WORDS.findall(requested)))


def past_event(query: str, clause: str) -> bool:
    question = _PAST_ACTION.match(query)
    if not question or re.search(r"\b(?:or|and|why|think|recommend)\b", query, re.I):
        return False
    event = _EVENT.fullmatch(clause)
    if not event:
        return False
    verb = _PAST_FORMS[event["past"].lower()] if event["past"] else event["base"]
    if not verb:
        return not event["object"]
    return verb.lower() == question[1].lower() and bool(
        event["object"] and _english_object(query, event["object"].casefold(), False)
    )


def _english_action(query: str, action: re.Match) -> str | None:
    verb = " ".join(action["verb"].lower().split())
    if verb in {"book", "reserve"} and not (_BOOKING.search(query) or _TICKETED.search(query)):
        return None
    if verb in {"renew", "drop"} and not _SUBSCRIPTION.search(query):
        return None
    obj = action["object"].strip().casefold().removesuffix(" in a heartbeat")
    repeat = obj.endswith(" again")
    if repeat:
        obj = obj.removesuffix(" again").strip()
    activity = _EN_USE.search(obj)
    if activity and _EN_PRACTICE.search(query):
        obj = obj[:activity.start()]
    if verb == "leave":
        location = _LEAVE_BEHIND.search(obj)
        if not location:
            return None
        obj = obj[:location.start()]
    if not _english_object(query, obj, repeat):
        return None
    decline = verb in {"pass on", "leave", "skip", "drop", "omit"}
    if decline and action["refusal"]:
        return None
    return "negative" if decline or action["refusal"] else "positive"


def direct_advice(query: str, clause: str) -> str | None:
    if _LOGISTICS.search(query):
        return None
    value = _EN_VALUE.fullmatch(clause)
    if value and _english_object(query, value["object"].casefold(), False):
        negated = value["isnt"] or value["arent"] or value["not"]
        if negated and value["doubt"]:
            return None
        return "negative" if negated or value["doubt"] else "positive"
    if _BUY_QUERY.search(query) and not _NEGATED_PROPOSAL.search(query):
        other = _KO_OTHER.match(clause)
        if other and not re.search(r"다른|딴", query) and re.fullmatch(lex.BUY_ADVICE, clause[other.end():]):
            return "negative"
    directive = _EN_DIRECTIVE.fullmatch(clause)
    if not directive:
        return None
    if directive["verb"].lower() in {"book", "reserve", "renew", "drop", "skip"}:
        if not _EN_EVALUATION.search(query) or re.search(r"\b(?:drop|skip|avoid|cancel|stop)\b", query, re.I):
            return None
    if (directive["verb"].lower() in {"buy", "purchase", "order"} and not directive["refusal"]
            and directive["object"].lower() in {"something else", "another one", "a different one"}
            and _BUY_QUERY.search(query) and not re.search(r"\b(?:else|another|different)\b", query, re.I)):
        return "negative"
    return _english_action(query, directive)


def _grounded_commitment(query: str, clause: str) -> str | None:
    if _LOGISTICS.search(query):
        return None
    vote = _EN_VOTE.fullmatch(clause)
    if vote and _english_object(query, vote["object"], False):
        return "positive"
    direct = _EN_DIRECT.fullmatch(clause)
    if direct:
        return _english_action(query, direct)
    if (_KO_FOREIGN.search(clause) or _KO_REPORT.search(clause)
            or lex.COMPULSION.search(clause) or lex.ATTRIBUTION.search(clause)):
        return None
    words = _tokens(query)
    purchase = _KO_PURCHASE.fullmatch(clause)
    if (purchase and (_QUERY_CHOICE.search(query) or _PROPOSAL.search(query))
            and not _PROCEDURE.search(query) and not re.search(r"(?:거나|아니면|또는|중에서|대신)", query)):
        obj = _tokens(purchase["object"])
        if obj and obj <= words and not _RELATIVE.intersection(purchase["object"].split()):
            return "negative" if purchase["neg"] else "positive"
    if not _QUERY_CHOICE.search(query):
        return None
    vote = _KO_VOTE.search(clause)
    if vote and any(w.startswith(vote["act"]) for w in words):
        speaker = clause[:vote.start()].strip()
        if not speaker or _SELF.match(speaker):
            return "positive" if vote["vote"] == "찬성" else "negative"
    switch = _KO_SWITCH.fullmatch(clause)
    if switch:
        prefix = _SELF.sub("", switch["before"]).strip()
        if not prefix:
            return "negative"
        # A choice can have a place/time adjunct, such as going to work.
        # Its location must also occur in the question.
        scene = re.fullmatch(r"([가-힣]{1,12})(?:에|에서|으로)\s+(?:갈|쓸|볼|먹을|일할)\s*때(?:는|에는)?", prefix)
        if scene and any(w.startswith(scene[1]) for w in words):
            return "negative"
    intent = _KO_INTENT.fullmatch(clause)
    if intent and _SELF.match(intent["object"]):
        nouns = list(_ROLE.finditer(intent["object"]))
        objects = [m["head"] for m in nouns if m["case"] in {"을", "를"}]
        if objects and any(w not in words and w not in {"그것", "이것"} for w in objects):
            return None
        if _tokens(intent["object"]) & words or (not objects and intent["act"] in query):
            return "positive"
    return None


def named_choice(query: str, clause: str) -> bool:
    """An explicit action on another object must not fall back to a generic action verb."""
    if _EN_DIRECT.fullmatch(clause):
        return True
    advice = lex.PURCHASE_ADVICE.search(clause)
    if not advice:
        return False
    component = _KO_COMPONENT.search(clause, 0, advice.start())
    return bool((_KO_OTHER.match(clause) and not re.search(r"다른|딴", query))
                or (component and component[1] not in query))


def final_commitment(query: str, clause: str) -> str | None:
    if _PASS.fullmatch(clause) and _BUY_QUERY.search(query):
        return "negative"
    match = _COMMITMENT.fullmatch(clause)
    if not match:
        return _grounded_commitment(query, clause)
    if match["decline"]:
        return "negative"
    if _NEGATED_PROPOSAL.search(query):
        return None
    if match["accept"]:
        return "positive"
    keep = bool(_KEEP_CHOICE.search(query))
    change = bool(_NEW_CHOICE.search(query))
    if keep == change:
        return None
    return "positive" if keep else "negative"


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
    # In a choice between A and B, the phrase after "among" names the proposed option.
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
        if (not match or _COMMITMENT.fullmatch(clause) or lex.ATTRIBUTION.search(clause) or lex.COMPULSION.search(clause)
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
