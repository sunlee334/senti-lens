from __future__ import annotations

import re
from collections.abc import Callable
from enum import Enum, auto

from ..data import Decision, Span
from . import lexicon as lex
from .multilingual import _QUESTION, _ids, _language, _parts, _target_text, opposing_verdict
from .outcomes import (
    _CLAUSE, _DEFER, _EXPLICIT, _INTRODUCES_SPEECH, _MONEY, _MULTIPLE, _NOW, _PROPOSAL, _SOFT_PUNCT,
)
from .reply_purpose import Purpose, _purpose
from .scope import _ACTION, _BREAK, _NEGATION


class _Time(Enum):
    NOW = auto()
    LATER = auto()


_IMMEDIATE = lex.pattern(_NOW.pattern + r"""
    |\b(?:immediately|right\s+away|tonight|this\s+(?:morning|afternoon|evening)|sofort|gleich)\b
    |바로|당장|เดี๋ยวนี้|ทันที|今(?!の|回|度|年|月|後|週|晚|天)|[马馬]上|فورا
""")
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_FUTURE = lex.pattern(rf"""
    \b{_WEEKDAY}\b|วัน(?:จันทร์|อังคาร|พุธ|พฤหัสบดี|ศุกร์|เสาร์|อาทิตย์)|الأسبوع\s+(?:المقبل|القادم)|
    \b(?:tomorrow|later|next\s+(?:week|month|year)|morgen|später|nächst\w*\s+(?:Woche|Monat|Jahr))\b
    |내일|나중에|다음\s*(?:주|달)|พรุ่งนี้|สัปดาห์หน้า|เดือนหน้า|غدا|الغد|明日|来週|来月|明天|下[周週月]
""")
_WAIT = lex.pattern(r"""
    \b(?:wait(?:ing)?|hold(?:ing)?\s+off|postpon\w+|delay(?:ing)?|(?:ab)?warten|warte|verschieb\w+)\b
    |\b(?:not\s+yet|put\s+(?:it|that|this)\s+off)\b|(?:아직|지금|당장)은?\s*(?:사|구매하)지\s*마|기다[리릴려렸]|미루|미룰|보류|연기하
    |รอ(?:ถึง|จน|พรุ่งนี้|สัปดาห์|เดือน)|เลื่อน(?:การ|ไป)|انتظ[ار]|[أا]نتظر|تأجيل
    |待[つちっ]|等到|再等|建[议議]等|[暂暫][缓緩]|推[迟遲]
""")
_ASK = lex.pattern(_PROPOSAL.pattern + r"""
    |^\s*(?:(?:can|may)\s+(?:i|we)|is\s+it\s+worth\s+waiting)\b
    |하는\s*게\s*좋을|하는\s*것이\s*좋을|[吗嗎]\s*[？?]?$|いいですか|てもいい(?:かな|か)|待ちますか
""")
_BUY = lex.pattern(_MONEY.change.pattern + r"|\bbuying\b|사세요|사는\s*(?:걸|것)|사겠습니다|اشتر(?:وا)?|بالشراء")
_ACTIONS = lex.pattern(r"""
    (?P<print>\bprinting\b|نطبع|الطباعة)
    |(?P<send>보낼|발송|전송|寄出|寄送|再寄|verschick\w*|Versand)
    |(?P<launch>نطلق|إطلاق|เปิดรับ|เลื่อนไปเปิด)
    |(?P<book>أحجز|احجز|حجزها)
    |(?P<collect>去[取拿])
""")
_KO_ADVICE = r"(?:는\s*(?:것을|걸|편을)|기(?:를)?)\s*(?:추천|권장|권)(?:합니다|해요|드립니다|하겠습니다)"
_TH_END = r"(?:ก่อน)?(?:นะ)?(?:ครับ|ค่ะ|คะ)?"
_EN = r"(?:(?:I|we)\s+(?:recommend|suggest|advise|would)|I['’]d|you\s+should|please)"
_DELAY = lex.pattern(rf"""
    (?:{_EN}\s+)?(?:wait(?:ing)?|hold(?:ing)?\s+off|put(?:ting)?\s+(?:it|that|this)\s+off|(?:postpone|postponing|delay(?:ing)?)
        (?:\s+(?:the\s+)?(?:purchase|buying|order|printing|it))?)
        (?:\s+(?:until|till|for)\s+(?:tomorrow(?:\s+morning)?|next\s+(?:week|month)|{_WEEKDAY}|now|a\s+while
            |(?:the\s+)?[\w-]+\s+confirm(?:s|ed)?(?:\s+in\s+writing)?
            |(?<=until\s)(?:(?!not\b|never\b)[\w-]+\s+){{1,5}}tomorrow))?
        (?:\s+to\s+buy\s+(?:it|([\w-]+)))?
    |(?:please\s+)?(?:don['’]t|do\s+not)\s+buy\s+(?:it\s+)?yet|not\s+yet
    |(?:아직|지금|당장)은?\s*(?:사|구매하)지\s*마세요
    |(?:(?:저는|저라면)\s*)?(?:(?:일단|지금은|오늘은)\s*)?(?:(?:([\w-]+)\s+)?(?:구매|주문|구입|인쇄)[를을는은]?\s*)?
        (?:(?:내일|다음\s*(?:주|달))까지\s*|조금\s*더\s*)?
        (?:기다리|미루|보류하|연기하)(?:세요|십시오|겠습니다|{_KO_ADVICE})
    |(?:발송|전송|인쇄|구매|주문)(?:은|는|을|를)?\s*(?:내일|다음\s*(?:주|달))(?:\s*(?:아침|오후|저녁))?(?:로|으로)\s*미루세요
    |(?:แนะนำให้|ควร|ผมจะ|ฉันจะ)?รอ(?:จน)?(?:ถึง)?(?:พรุ่งนี้|สัปดาห์หน้า|เดือนหน้า){_TH_END}
    |เลื่อนไปเปิดวัน(?:จันทร์|อังคาร|พุธ|พฤหัสบดี|ศุกร์|เสาร์|อาทิตย์)(?:ดีกว่า)?{_TH_END}
    |(?:(?:[أا]نصح(?:كم?)?|[أا]وصي(?:كم?)?)\s+ب(?:ال)?(?:انتظار|تأجيل\s+(?:الشراء|الطباعة|إطلاق(?:ها|ه)?))|انتظر(?:وا)?)
        (?:\s+(?:حتى|إلى)\s+(?:صباح\s+)?(?:الغد|غدا|الأسبوع\s+(?:المقبل|القادم)))?
    |(?:我?建[议議])?推[迟遲]到(?:明天|下[周週月][一二三四五六日]?)(?:再(?:寄|[买買]))?
    |(?:明日|来週|来月)まで待(?:つ(?:ことを(?:お?すすめ|お?勧め)します|ほうがいいです)|ったほうがいい(?:です|よ)?|ってください|ちましょう)
    |(?:我(?:建[议議]|[会會])|[请請]|可以)?等到?(?:明天|下[周週月])(?:再[买買])?(?:吧)?
    |(?:ich\s+empfehle,?\s+|ich\s+würde\s+)?bis\s+(?:morgen|nächste\s+Woche)\s+(?:zu\s+)?warten
    |verschieb(?:e|t)?\s+(?:den\s+Versand|es)\s+(?:lieber\s+)?auf\s+morgen
    |warte(?:t)?\s+(?:lieber\s+)?bis\s+(?:morgen|nächste\s+Woche|heute\s+(?:Nachmittag|Abend))
        (?:,\s*dann\s+[^,?!]{{1,80}})?
""")
_BUY_ADVICE = lex.pattern(rf"""
    (?:{_EN}\s+)?(?:buy(?:ing)?|purchase|order)(?:\s+(?:it|this|that|([\w-]+)))?
        \s+(?:right\s+now|now|today|tomorrow|later|next\s+(?:week|month|year))(?:\s+instead)?
    |(?:([\w-]+?)[을를]\s*)?(?:(?:기다리지|(?:지금|오늘)(?:은)?(?:\s*사지)?)\s*말고\s*)?
        (?:지금|오늘|내일|나중|다음\s*(?:주|달))(?:에|은|는|까지\s*기다렸다가)?\s*(?:바로\s*)?(?:([\w-]+?)[을를]\s*)?
        (?:사|구매하|구입하|주문하)(?:세요|십시오|겠습니다|{_KO_ADVICE})
    |(?:我建[议議]|[请請]|我[会會])?(?:[现現]在|今天|明天|下[周週月])(?:就|再)?[买買]([\w-]+?)?(?:吧)?
    |(?:แนะนำให้|ควร)?ซื้อ(?:ตอนนี้|วันนี้|พรุ่งนี้){_TH_END}
    |(?:[أا]نصحكم?\s+بالشراء|اشتر(?:وا)?)\s+(?:الآن|اليوم|غدا)
    |(?:今(?:すぐ)?|今日|明日|来週|来月)(?:に)?買(?:うことをおすすめします|ってください|いましょう)
    |(?:ich\s+empfehle,?\s+|ich\s+würde\s+)(?:es\s+)?(?:jetzt|heute|morgen|später)\s+(?:zu\s+)?kaufen
""")
_YES = lex.pattern(r"^(?:yes|ja|네|응|예|ใช่|نعم|はい|对|對|是的)[,，、،\s]+(?:go\s+ahead\s+and\s+)?")
_WAIT_FOR = lex.pattern(r"""
    (?:I['’]d\s+|I\s+would\s+)?wait\s+for\s+(?:the\s+)?(?P<en>[\w-]+(?:\s+[\w-]+){0,3})
    |(?P<ko>[가-힣]{2,12}?)\s+(?:[가-힣]{1,8}\s+)?때까지\s*기다(?:리자|리세요|립시다)
    |(?P<ja>[^、。？！\s]{2,16})まで待(?:ちましょう|ってください)
    |รอให้(?P<th>[ก-๛]{2,20})ก่อน(?:ค่อย[ก-๛]{1,14})?
    |warte\s+(?:(?:die|das|den)\s+)?(?:nächste[nrs]?\s+)?(?P<de>[\w-]+)\s+ab
""")
_WAIT_THEN_ACT = lex.pattern(r"""
    [一-龥ぁ-んァ-ヴ]{1,24}まで待ってから([一-龥ぁ-ん]{1,10}?)(?:た|だ)ほうがいい(?:です|よ)?
    |(?:我?建[议議]|[请請])等[^，。？！\s]{1,24}再([一-龥]{2,8}?)吧?
    |(?:ควร|แนะนำให้)?รอให้[ก-๛]{1,24}ก่อน(?:แล้ว)?ค่อย([ก-๛]{2,16}?)(?:ดีกว่า)?(?:นะ)?(?:ครับ|ค่ะ)?
""")
_DELAY_TOPIC = lex.pattern(r"^([一-龥ぁ-ん]{1,12})[うくすつぬぶむる]のは")
_NOW_ACTION = lex.pattern(r"(?:احجز(?:ها|ه)?\s+الآن|[现現]在就?去[取拿])")
_RECONSIDER = lex.pattern(r"^(?:actually|on\s+second\s+thought|다시\s*생각해\s*보니)\s*[,，]\s*")


def _action(text: str) -> str | None:
    if _BUY.search(text):
        return "buy"
    match = _ACTIONS.search(text) or _ACTION.search(text)
    return match.lastgroup if match else None


def _mentions(topic: str, term: str) -> bool:
    term = term.casefold()
    if term not in topic:
        return False
    if term[0].isascii():
        return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(term)}(?![a-z0-9_-])", topic))
    return True


def timed_verdict(query: str, answer: str, visible: Callable[[str], str]) -> Decision | None:
    if not (_WAIT.search(answer) or _FUTURE.search(answer) or _IMMEDIATE.search(answer)
            or "รอให้" in answer):
        return None
    q = _target_text(query, visible(query))
    if not _ASK.search(q) or _purpose(q) is not Purpose.ASSESS or _NEGATION.search(q):
        return None
    waiting = _WAIT.search(q) or "รอให้" in q
    if _MULTIPLE.search(q):
        return _DEFER if waiting and _WAIT.search(visible(answer)) else None
    ids = set(_ids(q))
    if len(ids) > 1:
        return None
    action = _action(q)
    proposed = None
    future = _FUTURE.search(q)
    if waiting or future:
        proposed = _Time.LATER
    elif _IMMEDIATE.search(q):
        proposed = _Time.NOW
    if not action and not waiting and proposed is not _Time.NOW:
        return None
    masked = _target_text(answer, visible(answer))
    profile = _language(masked, q)
    if profile and profile.generate.search(q):
        return None
    revision = profile.correction if profile else lex.REVISION
    unsure = profile.uncertain if profile else lex.UNKNOWN
    reported = profile.reported if profile else lex.ATTRIBUTION
    personal = profile.personal_choice if profile else lex.PERSONAL_FRAME
    topic = q.casefold()
    selected: dict[_Time, Span] = {}
    refusal = None
    uncertain = False
    quoted = False
    for left, right, ending in _parts(masked, _BREAK):
        clause = _CLAUSE.fullmatch(masked, left, right)
        if not clause or _QUESTION.search(ending):
            continue
        text = clause[1]
        if quoted:
            quoted = False
            if _WAIT.search(text) or _BUY_ADVICE.fullmatch(text):
                uncertain = not selected
                continue
        if text.endswith((":", "：")) or (reported.search(text) and _INTRODUCES_SPEECH.search(text)):
            quoted = True
            continue
        if correction := revision.match(text) or _RECONSIDER.match(text):
            selected.clear()
            refusal = None
            uncertain = False
            text = text[correction.end():].lstrip(_SOFT_PUNCT)
        if frame := personal.match(text):
            text = text[frame.end():].lstrip(_SOFT_PUNCT)
        text = _YES.sub("", text)
        if not text:
            continue
        if (lead := _DELAY_TOPIC.match(text)) and lead[1] in q:
            text = text[lead.end():]
        delay = _DELAY.fullmatch(text)
        if not delay and proposed is _Time.NOW:
            delay = _WAIT_THEN_ACT.fullmatch(text)
        if not delay and waiting:
            delay = _WAIT_FOR.fullmatch(text)
        purchase = _BUY_ADVICE.fullmatch(text)
        immediate = _NOW_ACTION.fullmatch(text) if action else None
        if not (delay or purchase or immediate):
            if reported.search(text) or lex.current_view_start(text):
                continue
            if selected and (unsure.search(text) or lex.RESERVATION.search(text) or lex.PENDING_RECOMMENDATION.search(text)):
                return _DEFER
            if (not (set(_ids(text)) - ids) and not _WAIT.search(text)
                    and ((profile and profile.negative.search(text)) or (_NEGATION.search(text)
                         and (_EXPLICIT.search(text) or lex.PURCHASE_ADVICE.search(text))))):
                refusal = Span("answer", *clause.span(1))
                continue
            if _WAIT.search(text) and not selected:
                uncertain = True
            elif _EXPLICIT.search(text):
                if selected:
                    return _DEFER if _Time.LATER in selected else None
                uncertain = False
            continue
        advised = _action(text)
        different_action = advised and advised != action and not (waiting and not action and advised == "buy")
        if (set(_ids(text)) - ids or different_action
                or any(obj and not _mentions(topic, obj) for obj in (delay or purchase or immediate).groups())):
            uncertain = not selected
            continue
        if purchase and not action and not future:
            return _DEFER
        scheduled = _FUTURE.search(text)
        if future and scheduled and future[0].casefold() != scheduled[0].casefold():
            return _DEFER
        when = _Time.LATER if delay or scheduled else _Time.NOW
        if proposed is None and delay:
            if _IMMEDIATE.match(text) and lex.current_view_start(masked):
                return None
            uncertain = not selected
            continue
        selected.setdefault(when, Span("answer", *clause.span(1)))
        uncertain = False
    if not selected:
        return _DEFER if uncertain else None
    if len(selected) > 1:
        return opposing_verdict(selected.values(), direct=True)
    when, span = next(iter(selected.items()))
    if proposed is None or when == proposed:
        if refusal:
            return opposing_verdict((span, refusal), direct=True)
        return Decision("positive", "direct_recommendation", (span,))
    return Decision("negative", "direct_rejection", (span,))
