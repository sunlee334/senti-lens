"""Decide which passages speak for the writer when a question requests a task."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto

from ..data import Decision, Span
from . import lexicon as lex
from .multilingual import _QUESTION, _SENTENCE_END, _ids, _parts


class Purpose(Enum):
    ASSESS = auto()
    GENERATE = auto()
    INFORM = auto()
    SUGGEST = auto()


@dataclass(frozen=True)
class PurposeVerdict:
    label: str | None
    reason: str
    span: Span


@dataclass(frozen=True)
class ReplyReading:
    visible: str
    fallback: PurposeVerdict | None = None


# The requested verb distinguishes writing a review from evaluating a review.
_WRITE = re.compile(
    r"(?:써|만들어|지어|적어|그려|붙여|이어\s*(?:써|가)|작성해?|창작해?|번역해?|옮겨|교정해?|다듬어|고쳐|바꿔)"
    r"\s*(?:[줘주줄]|보(?:세요|자)|봐|부탁)|(?:작성|작문|창작|번역|교정)\s*(?:부탁|요청|바랍니다)"
)
_ARTIFACT = re.compile(
    r"문구|문안|문장|대사|표어|슬로건|카피|인사말|안내문|안내장|소개(?:글|말)|이름|제목|대본|편지|메일|"
    r"목차|계획서|메시지|메세지|시나리오|키워드\s*목록|소설|동화|이야기|노래|역할극|후기|리뷰|광고|그림|(?<![가-힣])(?:글|시)(?:[을를로]|\s)"
)
_TRANSFORM = re.compile(
    r"(?:높임말|존댓말|반말|간접\s*화법)(?:로|로는)\s*(?:고쳐|바꿔|옮겨|다시\s*써)|"
    r"(?:번역|교정|통역)\s*(?:해|하라|부탁|좀)|(?:영어|한국어|일본어|중국어|독일어|불어|프랑스어)"
    r"(?:로|로는)\s*(?:(?:뭐라고|어떻게)\s*(?:해|쓰|말)|[?？]?$)|"
    r"(?:역할극|역할\s*놀이).{0,25}(?:하자|해\s*[줘주]|해\s*보)|"
    r"(?:역할|등장인물)로\s*.{0,16}(?:말해|답해|연기해)"
)
_DRAW_REQUEST = re.compile(r"그려\s*(?:줘|주세|줄래)")
_EN_COMPOSE = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:translate\b|(?:write|generate|draft|create)\s+"
    r"(?:[\w-]+\s+){0,5}(?:ad|advertisement|slogan|tagline|dialogue|copy|message|script|email)\b)", re.I,
)
_SUGGEST = re.compile(r"(?:추천|제안)\s*(?:해\s*(?:[줘주줄]|봐)|부탁|좀\s*해)")
_INFORMATION = re.compile(
    r"무엇|누구|어디|언제|얼마|(?<![가-힣])(?:왜|몇)(?![가-힣])|뭘까|뭔가|뭐(?:야|예요|에요|지|죠|라고)|"
    r"(?:누|어디|뭐라)고\s*(?:부르|하)|종류|줄거리|정의|뜻(?:은|이|을)|원리|설명해|알려\s*[줘주줄]|"
    r"이유|원인|차이점|시기(?:는|가)|뜻(?:이야|인가)|무슨\s*(?:표시|뜻|의미)|어떻게\s*(?:하|교체|설치|만들|연결)|(?:는|하는)\s*방법"
)
_JUDGMENT = re.compile(r"장단점|장점과\s*단점|어때|어떤가|어떠한가|어떻(?:게\s*(?:생각|평가|보)|습)|평가해|판단해|찬성하|반대하|권하나|추천하나|추천하시")
_SENTENCE = re.compile(r"[^\s.!?。！？](?:[^.!?。！？\n]|(?<=\d)\.(?=\d))*")
_LIST_ITEM = re.compile(r"(?m)^[ \t]*(?:[-*•][ \t]+|[0-9]{1,2}[.)][ \t]+)(?P<item>[^\n]+)")
_QUOTED = re.compile(r"""[“‘「『"']""")
_LABELLED_COPY = re.compile(r"(?:문구|문안|대사|표어|카피|번역문|초안|예시)(?:은|는|으로는)?[\s:：]*[“‘「『\"']")
_OUTSIDE_TEXT = re.compile(r"(?:별개로|별도로|제\s*(?:개인(?:적인)?\s*)?(?:의견|평가|판단|생각|입장)(?:으로는|은|에는|엔)|개인적으로(?:는)?)")
_REPORTED = re.compile(r"(?:다는|라는|라고|다고)\s*(?:하|합|했|말|전|적|쓰|들)|(?:에\s*따르면|에\s*의하면)")
_DIRECT = re.compile(
    r"(?:추천|비추천|찬성|반대|권장|권)(?:합니다|해요|한다|하지\s*않|하지\s*못)|권하지|"
    r"(?:제|내)\s*(?:평가|입장|의견|생각)|개인적으로|(?:저|나)(?:는|라면)\s|"
    r"(?:평가|생각)(?:합니다|해요)|(?:사지|보지)\s*않겠"
)
_REFUSAL = re.compile(
    r"(?:그려|작성해|만들어|번역해|수행해|제공해|도와)\s*(?:드릴|줄)\s*수(?:는|가)?\s*없|"
    r"(?:작성|생성|제작|실행|그리|그릴|번역|수행)(?:할|기|해)?\s*(?:수(?:는|가)?\s*없|는\s*불가능)|"
    r"(?:그|이|해당)\s*요청(?:에는|은|을)?\s*(?:응할\s*수\s*없|거절)|"
    r"요청(?:은|을)\s*거절(?:하겠습니다|합니다|할게요)(?![가-힣])"
)
_MISSING_INPUT = re.compile(
    r"(?:원문|자료|내용|주제|대상|문장|정보)(?:을|를|이|가|은|는)?\s*(?:먼저\s*|좀\s*|더\s*)?"
    r"(?:보내\s*[주줘]|알려\s*[주줘]|제공해\s*[주줘]|필요[합해]|없(?:어서|습니다))"
)
_UNANSWERED = re.compile(
    r"(?:알|확인할|판단할|특정할)\s*수\s*없|(?:판단|설명|확인)(?:을|를)?\s*(?:드리기|하기|하기가)\s*어렵|"
    r"(?:잘|아직)\s*모르겠"
)
_ACK = re.compile(
    r"^(?:[\s*#“”‘’\"']*(?:네|예|좋습니다|알겠습니다|물론(?:입니다|이죠|이야)?|"
    r"죄송(?:합니다|해요)|잠깐만요|(?:잠시만?\s*)?기다려\s*(?:주세요|주십시오)|요청하신.{0,24}(?:입니다|드리겠습니다)|다음과\s*같습니다|.{0,18}(?:작성|추천|번역)해\s*드리겠습니다)[\s*#,:]*)$"
)
_TOPIC = re.compile(r"^(?:[*#\s]*)([가-힣A-Za-z0-9_-]+?)(?:은|는|이란|란)\s+")
_REQUEST_WORD = re.compile(r"[가-힣]+|[A-Za-z][A-Za-z0-9_-]*")
_CLARIFICATION = re.compile(
    r"(?:배경|대상|분량|길이|문체|주제|형식|원문)(?:은|는|이|가|을|를)?\s*(?:언제|어디|무엇|뭐|어떻게|어떤|얼마)|"
    r"(?:어떤|무슨|어느).{0,24}(?:원하|말씀|뜻하|필요하)|(?:보내|알려|제공해)\s*(?:주시|줄\s*수)"
)


def _purpose(query: str) -> Purpose:
    if (_TRANSFORM.search(query) or _DRAW_REQUEST.search(query) or _EN_COMPOSE.match(query.lstrip())
            or (_WRITE.search(query) and _ARTIFACT.search(query))):
        return Purpose.GENERATE
    if _SUGGEST.search(query):
        return Purpose.SUGGEST
    if _JUDGMENT.search(query):
        return Purpose.ASSESS
    return Purpose.INFORM if _INFORMATION.search(query) else Purpose.ASSESS


_VOTE_QUESTION = lex.pattern(r"""
    (?:통과|가결|부결|승인|채택)(?:됐|되었|된\s*건|됐는지)|(?:투표|표결|개표)(?:\s*결과|에서.{0,28}어떻게\s*(?:됐|되었))
    |\b(?:did|was|were|has|have)\b.{0,100}\b(?:pass(?:ed)?|approv(?:e|ed)|reject(?:ed)?|adopt(?:ed)?|carried)\b
    |\bhow\s+did\b.{0,80}\b(?:vote|ballot|referendum)\b
    |\b(?:who|what|which)\b.{0,40}\bwon\s+(?:the\s+)?(?:vote|ballot|election)\b
    |نتيجة\s+التصويت|ผล(?:การ)?(?:ลงมติ|โหวต)|ผ่านการลงมติ|هل\s+(?:تمت?\s+(?:الموافقة|المصادقة|رفض)|وافق|رفض)
    |(?:可決|否決|承認)され(?:た|ました)|(?:案|議題)はどうなった|(?:採決|投票)(?:(?:の)?結果|で.{0,36}決まりましたか)
    |(?:通[过過]|否[决決]|[获獲]批)了[吗嗎]|(?:表[决決]|投票).{0,36}[结結]果
    |\bwie\s+ging\b.{0,40}\b(?:Abstimmung|Wahl)\b|\bwurde\b.{0,90}\b(?:angenommen|abgelehnt|genehmigt)\b
""")
_VOTE_RESULT = lex.pattern(r"""
    (?:부결|가결|통과|채택|승인|기각)(?:됐|되었)(?:습니다|어요|다)
    |^(?:(?:yes|no),?\s+)?(?:it|they|the\s+(?:motion|plan|proposal|bill|committee|council|board))\s+
        (?:(?:was|were|has\s+been|has)\s+)?(?:passed|failed|approved|rejected|adopted|carried)\b
    |\bwon\s+(?:with|by)\s+\d+\s+votes?\b
    |(?:ลงมติ|มติ)(?:ให้|ไม่)?ผ่าน|(?:ลงมติ|ชนะ).{0,48}คะแนน\s*[0-9๐-๙]|(?:ถูก|ได้รับการ)(?:ปฏิเสธ|อนุมัติ)
    |^(?:تمت?\s+(?:الموافقة|المصادقة|رفض)|وافق|رفض|أقر)\s+
    |(?:可決|否決|承認)され(?:ました|た)|\d+票.{0,48}に決まりました|(?:通[过過]|否[决決]|[获獲]批)了
    |\bwurde\b.{0,90}\b(?:angenommen|abgelehnt|genehmigt)\b
    |\blehnte[n]?\b.{0,64}\bmit\s+\d+\s+zu\s+\d+\s+Stimmen\s+ab\b
""")
_DELIVERY_QUESTION = lex.pattern(r"배송.{0,28}언제|언제.{0,28}(?:도착|배송)|\bwhen\b.{0,70}\b(?:arrive|delivered)\b")
_DELIVERY_RESULT = lex.pattern(r"""
    (?:도착|배송)(?:(?:합|됩|할\s*예정입)니다|(?:했|됐)습니다)
    |\b(?:was\s+delivered|arrived|will\s+arrive)\b
""")
_PROPOSAL_NAME = lex.pattern(r"(?<![가-힣])[가-힣]{1,30}안(?=은|이|을|\s)|\b(?:motion|proposal|plan|bill|budget)\b")


def reported_result(query: str, visible: str) -> Decision | None:
    if _VOTE_QUESTION.search(query):
        result = _VOTE_RESULT
    elif _DELIVERY_QUESTION.search(query):
        result = _DELIVERY_RESULT
    else:
        return None
    if _purpose(query) is Purpose.GENERATE:
        return None
    identifiers = set(_ids(query))
    subjects = {m[0].casefold() for m in _PROPOSAL_NAME.finditer(query)}
    for start, stop, ending in _parts(visible, _SENTENCE_END):
        text = visible[start:stop].strip()
        if (_QUESTION.search(ending) or not result.search(text) or lex.UNKNOWN.search(text)
                or lex.CONDITION.search(text) or set(_ids(text)) - identifiers):
            continue
        if subjects and any(m[0].casefold() not in subjects for m in _PROPOSAL_NAME.finditer(text)):
            continue
        left = visible.index(text, start, stop)
        return Decision("neutral", "factual_response", (Span("answer", left, left + len(text)),))
    return None


_EXPLICIT_APPRAISAL = re.compile(
    r"(?:좋습|좋아요|훌륭합|훌륭해요|별로(?:입니다|예요)|나쁩|나빠요|최악입니다|최고입니다|비쌉|편리합|불편합|괜찮습)|"
    r"별로(?:네요|군요|다)|(?:기|기에)\s*(?:좋|나쁘|적합|부적합)|(?:좋은|나쁜|훌륭한)\s*(?:선택|제품|대안|영화)"
)


def _declines_task(query: str, words: str) -> bool:
    refusal = _REFUSAL.search(words)
    if not refusal or _REPORTED.search(words) or lex.ATTRIBUTION.search(words) or lex.CONDITION.search(words):
        return False
    if _TRANSFORM.search(query) and not re.search(r"번역|교정|통역|옮기|바꾸", words):
        return False
    actor = _TOPIC.match(words)
    if actor and actor[1] not in {"저", "나", "저희", "제", "요청", "그림", "번역", "작성"}:
        return False
    if refusal[0].startswith(("그릴", "그려", "그리")):
        return bool(re.search("그림|그려|그리", query))
    if refusal[0].startswith("번역"):
        return bool(_TRANSFORM.search(query))
    return True


# Match grounded content across Korean particles and declarative endings.
_TERM_END = re.compile(r"(?:입니다|이에요|예요|이야|(?<=표시)야|(?<=의미)야|에서는|으로는|에서|에게|에는|으로|이란|이라면|이라는|까지|부터|들이|들을|[은는이가을를의과와도에])$")
_GRAMMAR = set("""
    이 그 저 및 할 수 것 좀 잘 좀더 어떤 이유 원인 시기 경우 설명 방법 정보 관련 대해 왜 몇 무슨
    얼마 어디 누구 언제 의 과 와 을 를 에 은 는 있 대하 가장 다음 질문 이런
""".split())
_INDIRECT_QUESTION = re.compile(r"(?:는지|인지|할지|일지|을지)\s*(?:궁금|묻|물어|알고\s*싶|알려\s*주)")
_ASSERTION_END = re.compile(r"(?:[가-힣](?:다|요|이야)|(?:표시|의미)야)[\s*\)\]”’]*$")
_GENITIVE_TOPIC = re.compile(r"^\s*(?:이 |그 )?([가-힣A-Za-z0-9_-]+)의\s+")
_COUNT_UNITS = r"시간|정거장|차례|개|회|번|명|년|시|분|층|살|대|곳|장|역"
_COUNT = re.compile(rf"(?:[0-9]+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*({_COUNT_UNITS})")
_AUTHOR_STANCE = re.compile(r"(?:추천|비추천|권장|찬성|반대)(?:합니다|해요|한다|하지\s*않)|권하지|"
                            r"(?:(?:제|내)\s*(?:생각|평가|결론|판단|의견|입장)|개인적으로|전반적으로|전체적으로|총평)")
_DEFINITION = re.compile(r"(?:을|를)\s*(?:의미|뜻|가리)|라고\s*(?:부릅|불러|한다|합니다|해요)|"
                         r"(?:때문|결과|역할|특징)(?:입니다|이에요)|(?:의미|사용|구성|형성)(?:합|됩|했|되었)")
_GENERIC_TOPIC = {"원인", "이유", "결과", "정답", "답", "하나", "예", "방법", "그것", "이것", "문제", "단계", "특징", "정의", "제", "저"}


def _terms(text: str) -> set[str]:
    result = set()
    previous_word = ""
    previous_end = 0
    for match in _REQUEST_WORD.finditer(text.casefold()):
        token = match[0]
        if len(token) > 1:
            token = _TERM_END.sub("", token)
        if token and token not in _GRAMMAR and not _INFORMATION.search(token) and not _REQUEST_STOP.match(token):
            result.add(token)
            if previous_word and text[previous_end:match.start()].isspace() and not token.isascii():
                result.add(previous_word + token)
            previous_word = token if not token.isascii() else ""
        else:
            previous_word = ""
        previous_end = match.end()
    return result


_COUNT_QUESTION = re.compile(rf"몇\s*({_COUNT_UNITS})")
_SHORT_ANSWERS = {
    "언제": re.compile(r"(?:(?:[0-9]{2,4}년\s*)?(?:[0-9]{1,2}월\s*)?[0-9]{1,2}일|[0-9]{4}년)"),
    "어디": re.compile(r"[가-힣]{2,12}(?:역|광장|도서관|공원|박물관|항구|광역시)"),
    "누구": re.compile(r"[가-힣]{2,5}\s*(?:씨|교수|박사|작가|감독)"),
}
_COPULA_END = re.compile(r"(?:입니다|이에요|예요)$")


def _expected_form(query: str) -> str | None:
    unit = _COUNT_QUESTION.search(query)
    if unit:
        return unit[1]
    return next((word for word in _SHORT_ANSWERS if word in query), None)


def _typed_answer(expected: str | None, text: str) -> bool:
    if expected is None:
        return False
    value = _COPULA_END.sub("", text.strip())
    if expected in _SHORT_ANSWERS:
        return bool(_SHORT_ANSWERS[expected].fullmatch(value))
    count = _COUNT.fullmatch(value)
    return bool(count and count[1] == expected)


def _read_information(query: str, answer: str, visible: str) -> ReplyReading:
    terms = _terms(query)
    query_lower = query.casefold()
    expected = _expected_form(query_lower)
    anchor = unresolved = None
    own = []
    query_subject = _GENITIVE_TOPIC.match(query_lower) or _TOPIC.match(query_lower)
    for sentence in _SENTENCE.finditer(answer):
        start = sentence.start()
        end = start + len(sentence[0].rstrip())
        text = visible[start:end]
        if not text.strip() or _ACK.fullmatch(text.strip()):
            continue
        span = Span("answer", start, end)
        question = answer[end:end+1] in {"?", "？"}
        if _MISSING_INPUT.search(text) or _UNANSWERED.search(text) or lex.UNKNOWN.search(text) or (
            question and (_CLARIFICATION.search(text) or re.fullmatch(r"(?:어느|어떤|무슨)\s+\S{1,18}(?:인가요|입니까)", text.strip()))
        ):
            if unresolved is None:
                unresolved = PurposeVerdict(None, "insufficient_context", span)
            continue
        if question or _INDIRECT_QUESTION.search(text) or lex.ATTRIBUTION.search(text) or _REPORTED.search(text):
            continue
        owner = _GENITIVE_TOPIC.match(text)
        topic = _TOPIC.match(text) or owner
        named = topic and topic[1].casefold()
        linked = bool(terms.intersection(_terms(text)))
        matches_topic = named in terms
        if named and query_subject and named not in _GENERIC_TOPIC and not matches_topic:
            continue
        appraisal = _EXPLICIT_APPRAISAL.search(text)
        if (_AUTHOR_STANCE.search(text) and lex.PREDICATE.search(text)) or (
            appraisal and (matches_topic or lex.SELF.search(text) or (
                not named and linked and text[appraisal.end():].strip() in {"", "니다", "네요", "습니다"}
            ))
        ):
            own.append((start, end))
            continue
        # A named owner of the same attribute is a different subject, even
        # though both the query and the sentence repeat that attribute.
        if named and not matches_topic and named not in _GENERIC_TOPIC and not linked:
            continue
        if anchor is not None:
            continue
        factual_form = _ASSERTION_END.search(text) or _DEFINITION.search(text) or lex.FACT.search(text)
        procedure = lex.PROCEDURE.search(text)
        if ((linked or matches_topic) and (factual_form or procedure)) or _typed_answer(expected, text):
            reason = "procedural_response" if procedure else "factual_response"
            anchor = PurposeVerdict("neutral", reason, span)

    if own:
        parts = []
        last = 0
        for start, end in own:
            parts.extend((" " * (start - last), visible[start:end]))
            last = end
        parts.append(" " * (len(visible) - last))
        return ReplyReading("".join(parts))
    return ReplyReading(" " * len(visible), unresolved or anchor)


_EXTERNAL_LIST = re.compile(
    r"(?<![가-힣])(?!(?:제가|내가|우리가|저희가)\s)[가-힣]+(?:가|이|에서)\s*(?:(?:직접|미리|이미)\s*)?"
    r"(?:남긴|작성한|추천한|고른|선정한|추린|보낸|제공한|제시한)"
)
_LIST_DISCLAIMER = re.compile(
    r"추천(?:할\s*수\s*없|하기\s*어렵|하지\s*않)|비추천|"
    r"(?:단순|가능한).{0,12}(?:후보|목록)|(?:후보|보기|선택지|예시|목록)일\s*뿐|"
    r"(?:추천|선정)(?:은|이)\s*아[니닙]|우열을\s*(?:정하|가리)기\s*어렵"
)
_REQUEST_SUFFIX = re.compile(r"(?:들을|에서|으로|들이|할지|하는|하려고|[을를은는이가만])$")
_REQUEST_STOP = re.compile(r"^(?:추천|제안|알려|부탁|어떻|어떤|아래|다음|주세요|해줘|가능|몇\s*개)")
_LIST_CONCLUSION = re.compile(r"결론|최종|정정|종합|철회|번복|다시\s*생각|마지막으로")


def _read_suggestions(query: str, answer: str, visible: str) -> ReplyReading:
    sole_reply = visible.strip(" .!?。！？\n")
    promise = re.fullmatch(r"(.*?)추천해\s*드리겠습니다", sole_reply)
    if promise and promise[1].strip() in query:
        return ReplyReading(" " * len(visible))

    choices = [item for item in _LIST_ITEM.finditer(visible) if re.search(r"\w", item["item"])]
    if len(choices) < 2:
        return ReplyReading(visible)
    first = choices[0]
    introduction = visible[:first.start()]
    terms = {_REQUEST_SUFFIX.sub("", m[0]).casefold() for m in _REQUEST_WORD.finditer(query)}
    requested = {term for term in terms if len(term) > 1 and not _REQUEST_STOP.match(term)}
    intro_lower = introduction.casefold()
    linked = any(term in intro_lower for term in requested)
    if not linked and not introduction.strip():
        shared_items = sum(bool(requested.intersection(_terms(item["item"]))) for item in choices)
        linked = shared_items >= 2
    if not linked:
        # A heading can omit the category when a listed recommendation names it.
        for item in choices:
            words = item["item"].casefold()
            if _DIRECT.search(words) and any(term in words for term in requested):
                linked = True
                break
    endorsed = linked and not any(
        marker.search(introduction) for marker in
        (_REPORTED, _EXTERNAL_LIST, _UNANSWERED, _LIST_DISCLAIMER, lex.CONDITION, lex.ATTRIBUTION)
    )
    chunks = [introduction if endorsed or _LIST_DISCLAIMER.search(introduction)
              else " " * len(introduction)]
    cursor = first.start()
    for item in choices:
        chunks.append(visible[cursor:item.start()])
        # A correction expressed inside a list still belongs to the writer.
        conclusion = _LIST_CONCLUSION.search(item["item"]) and _DIRECT.search(item["item"])
        chunks.append(item[0] if conclusion and linked else " " * len(item[0]))
        cursor = item.end()
    chunks.append(visible[cursor:])
    remaining = "".join(chunks)
    if not endorsed:
        return ReplyReading(remaining)
    start, end = first.span("item")
    end = start + len(answer[start:end].rstrip())
    return ReplyReading(remaining, PurposeVerdict("positive", "suggested_options", Span("answer", start, end)))


def read_reply_purpose(query: str, answer: str, visible: str) -> ReplyReading:
    """Read a quote-masked query, the normalized answer and its equal-length masked text."""
    purpose = _purpose(query)
    if purpose is Purpose.ASSESS:
        return ReplyReading(visible)
    if purpose is Purpose.SUGGEST:
        return _read_suggestions(query, answer, visible)

    if purpose is Purpose.INFORM:
        return _read_information(query, answer, visible)

    pieces = []
    cursor = 0
    delivered = unresolved = None
    authored = False
    first_quote = _QUOTED.search(answer)
    labelled_copy = _LABELLED_COPY.search(answer) if first_quote else None
    for match in _SENTENCE.finditer(answer):
        start = match.start()
        end = start + len(match[0].rstrip())
        text = answer[start:end]
        words = visible[start:end]
        span = Span("answer", start, end)
        if not re.search(r"[\w가-힣]", text) or _ACK.fullmatch(text):
            keep = False
        elif _MISSING_INPUT.search(words) or (
            end < len(answer) and answer[end] in "?？" and _CLARIFICATION.search(words)
        ):
            unresolved = PurposeVerdict(None, "insufficient_context", span)
            keep = False
        elif _declines_task(query, words):
            unresolved = PurposeVerdict("negative", "declined_request", span)
            keep = False
        else:
            marker = _OUTSIDE_TEXT.search(words)
            after_quote = first_quote and first_quote.start() < start
            before_copy = labelled_copy and end <= labelled_copy.start()
            own_statement = (before_copy or after_quote) and lex.SELF.search(words) and lex.PREDICATE.search(words)
            separate_comment = marker and (before_copy or delivered or "별개" in marker[0] or "별도" in marker[0]
                                            or "제 의견" in marker[0] or "제 평가" in marker[0])
            keep = bool(separate_comment or own_statement) and not _REPORTED.search(words)
            if keep:
                authored = True
            elif delivered is None:
                delivered = PurposeVerdict("neutral", "generated_content", span)
        if not keep:
            pieces.extend((visible[cursor:start], " " * (end - start)))
            cursor = end
    pieces.append(visible[cursor:])
    return ReplyReading("".join(pieces), None if authored else unresolved or delivered)
