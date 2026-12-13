"""Resolve restricted directives and the prerequisites of recommendations."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from ..data import Decision, Span
from . import lexicon as lex
from .multilingual import _QUESTION, _SENTENCE_END, _language, _parts, _target_text
from .reply_purpose import Purpose, _purpose


_TASK = lex.pattern(r"""
    (?P<which>\b(?:which|what|welche[nrs]?)\b|어떤|어느|무슨|どの|どれ|哪些|哪[个個张張些]|(?:ใบ|ฉบับ|อัน|ชิ้น)?ไหน|[أا]ي\s+)
    |(?P<all>\b(?:all|each|every|everything|alle[nrs]?|jede[snr]?|sämtliche[nr]?)\b|모든|모두|(?<![가-힣])다\s+|전부|전체|全部|すべて|全て|所有|每[张張个個]?|
         ทุก(?:ใบ|ฉบับ|อัน|ชิ้น)?|ทั้งหมด|(?:كل|جميع)\s+)
    |(?P<only>\b(?:only|just|nur|lediglich)\b|만(?=[을를]?\s)|だけ|のみ|只|[仅僅]|เฉพาะ|เท่านั้น|فقط)
""")
_ACTION = lex.pattern(r"""
    (?P<print>\b(?:reprint|print|druck(?:en|e|t)?)\b|印刷|打印|列印|인쇄|출력|พิมพ์|(?:طباعة|طباعتها|[أا]طبع|اطبع))
    |(?P<replace>\b(?:replace|ersetz(?:e|en)?|tausch(?:e|en)?)\b|交換|更[换換]|교체|เปลี่ยน|استبد(?:ال|ل))
    |(?P<send>\b(?:send|resend|schick(?:e|en)?|send(?:e|en))\b|送[信付]|[发發]送|전송|발송|ส่ง|[أا]رسل)
    |(?P<remove>\b(?:delete|remove|lösch(?:e|en)?|entfern(?:e|en)?)\b|削除|[删刪]除|삭제|제거|ลบ|احذف)
    |(?P<check>\b(?:check|review|prüf(?:e|en)?)\b|確認|[检檢]查|확인|검사|ตรวจ|افحص)
""")
_PROPOSAL = lex.pattern(r"""
    \b(?:should|shall|must|do\s+(?:i|we)\s+need\s+to|soll(?:en|te[n]?)?|muss|müssen)\b
    |할까|해야|어떨|괜찮|ですか|ますか|[应應][该該]|需要|[吗嗎]|ควร|ไหม|هل\s
""")
_INSTRUCTION = lex.pattern(r"""
    ^(?:(?:please|bitte|only|just|nur|you\s+should|i['’]d)\s+)*\b(?:reprint|print|replace|send|resend|delete|remove|check|review|
        drucke?n?|ersetze?n?|tausche?n?|schicke?n?|sende?n?|lösche?n?|entferne?n?|prüfe?n?)\b
    |(?:하세요|하십시오|해\s*주세요|하겠습니다|してください|しましょう)$
    |^(?:[请請]?只|[请請]?[仅僅]|พิมพ์|เปลี่ยน|ส่ง|ลบ|ตรวจ|[أا]عد\s|اطبع|[أا]رسل|احذف|افحص|استبدل)
""")

_GRAMMAR = lex.pattern(r"""
    \b(?:i|we|you|please|should|shall|must|the|a|an|of|again|do|need|to|ich|wir|sie|bitte|soll(?:en|te[n]?)?|muss|müssen|
        der|die|das|den|dem|neu|erneut|aus)\b
    |(?:을|를)(?=\s|$)|다시|새로|(?:해야\s*하나요|해야\s*할까|할까|하세요|하십시오|하겠습니다|해\s*주세요)요?$
    |(?:し直|しなお)?(?:したほうがいい|した方がいい|すべき|すればいい|せばいい|してください|しましょう)(?:ですか)?$|再|を
    |我|[应應][该該]|[请請]|重新|[吗嗎]$|需要|ควร|ใหม่|ไหม$|บ้าง$|(?:هل|[أا]عيد|[أا]عد)\s+
""")
_NEGATION = lex.pattern(r"""
    \b(?:not|never|no|nicht|nie|kein[enrs]*)\b|n['’]t\b|지\s*(?:마|않|말)|(?<![가-힣])안\s+|不要|不[应應]|하지\s*말
    |ないで|ません|อย่า|ไม่|(?:^|\s)لا\s
""")


@dataclass(frozen=True)
class _Selection:
    action: str
    objects: str
    task: str


def _selection(text: str) -> _Selection | None:
    task = _TASK.search(text)
    verb = _ACTION.search(text)
    if not task or not verb or _NEGATION.search(text):
        return None
    words = _TASK.sub("", text[:verb.start()] + " " + text[verb.end():])
    words = _GRAMMAR.sub("", words).strip().casefold()
    words = words.replace("ป้ายชื่อ", "ป้าย").replace("namensschilder", "schilder")
    words = re.sub(r"\b([a-z]{3,})s\b", r"\1", words)
    objects = " ".join(words.split())
    return _Selection(verb.lastgroup, objects, task.lastgroup)


def _restricted(proposal: _Selection, text: str) -> str | None:
    reply = _selection(text)
    if not reply or not reply.objects or reply.task != "only" or not _INSTRUCTION.search(text) or proposal.action != reply.action:
        return None
    if proposal.task == "only":
        return "positive" if proposal.objects == reply.objects else None
    noun = proposal.objects
    if re.search(r"[a-zäöüß]", noun):
        noun = r"\b" + re.escape(noun) + r"\b"
        if not re.search(noun, reply.objects):
            return None
    elif noun not in reply.objects:
        return None
    if proposal.objects == reply.objects:
        return None
    return "neutral" if proposal.task == "which" else "negative"


_WHEN = lex.pattern(r"""
    \b(?:if|unless|provided\s+that|wenn|falls|sofern)\b|(?:[إا]ذا|لو)\s|ถ้า|หาก|如果|假如|只有|なら|であれば
    |(?:다|라|이|으|하|시|가|오|싸|지|되|려|(?<!\d)\d{1,9}\s*(?:분|시간|일|원|미터|킬로미터|km|kg|그램))면(?=[\s,，]|$)
""")
_RECOMMENDATION = lex.pattern(r"""
    \b(?:buy|purchase|take|order|skip|avoid|choose|recommend|get|pick|pass\s+on|leave|go\s+for|use|
        book|reserve|renew|drop|keep|replace|expire|lapse|save|stick\s+with)\b
    |추천|권장|권하지|권합니다|살래|구매할래|(?:찾|고르|선택하|사용하|사|구입하|구매하|갱신하|해지하|교체하|쓰)(?:겠|세요|지\s*마)
""")
_LOCAL_REQUIREMENT = lex.pattern(r"""
    必要|必須|需要|必[须須]|ต้องการ|تحتاج|brauchst|brauchen|benötigst|benötigen
    |(?:อย่า(?:เพิ่ง)?|ไม่(?:ควร|ต้อง|แนะนำให้)?)(?:ซื้อ|จอง|ลอง|ใช้|เลือก|สั่ง|สมัคร|เช่า)
    |但只有|aber\s+nur\s+wenn
""")
_OTHERWISE = lex.pattern(r"""
    \b(?:otherwise|else|sonst|andernfalls)\b|그렇지\s*않으면|아니면|그게\s*아니라면
    |そうでなければ|それ以外|否[则則]|不然|มิฉะนั้น|ไม่เช่นนั้น|و[إا]لا
""")
_BREAK = lex.pattern(_SENTENCE_END.pattern + rf"""
    |[,，、،]\s*(?={_OTHERWISE.pattern})
    |(?:[,，]\s*)?\b(?:but|however|aber|jedoch)\s+(?!(?:only|nur)\b)
    |(?:하지만|그러나|그래도|다만)(?=\s)|(?<=지만)\s+
    |(?:但是|但|不过|しかし|けれども|แต่|لكن)(?=我|私|僕|ผม|ฉัน|ني|\s+أنا)|ومع\s+ذلك
""")
_FEATURE = r"([^,，、،.;!?。؟\n]{1,96}?)"
_END = r"(?=$|[,，、،]|\s+(?:then|please|don['’]t|do|buy|choose|avoid|you|i)\b)"
_EN = rf"(?:really\s+)?(?:need|require|must\s+have)\s+{_FEATURE}"
_EN_REQUIRED = rf"{_FEATURE}\s+is\s+(?:essential|required|necessary|a\s+must)"
_KO = rf"{_FEATURE}(?:이|가|은|는|을|를)?\s*(?:꼭|반드시)?\s*(?:필요|필수)"
_JA = rf"{_FEATURE}(?:が|は)(?:どうしても)?(?:必須|必要)"
_ZH = rf"(?:必[须須](?:要有|要|有)?|需要(?:有)?){_FEATURE}"
_DE = rf"(?:eine?[srmn]?\s+)?{_FEATURE}"

_REQUIREMENTS = tuple((lex.pattern(when), lex.pattern(given)) for when, given in (
    (rf"\b(?:(?:but\s+)?only\s+)?if\s+you\s+{_EN}{_END}", rf"(?:i|we)\s+{_EN}"),
    (rf"\b(?:(?:but\s+)?only\s+)?if\s+{_EN_REQUIRED}{_END}", _EN_REQUIRED),
    (rf"{_KO}(?:하다면|하시다면|하시면|하면|라면|이면|일\s*경우)",
     rf"(?:저는\s*|나는\s*)?{_KO}(?:합니다|해요|하다|입니다|에요|예요|인데|한데|해서)?"),
    (r"(매일)\s*(?:쓰|사용하)(?:신다면|시면|면)", r"(매일)\s*(?:씁니다|써요|사용합니다|사용해요)"),
    (rf"(?:もし)?{_JA}(?:ならば?|であれば)", rf"(?:私(?:には|は))?{_JA}(?:です|だ)?"),
    (rf"(?:如果|假如|但?只有)[你您]?{_ZH}(?=$|[,，]|就)", rf"我?{_ZH}"),
    (rf"(?:ถ้า|หาก)(?:คุณ)?ต้องการ{_FEATURE}(?=$|\s|[,，]|ก็|อย่า|ควร)", rf"(?:ฉัน|ผม|เรา)?ต้องการ{_FEATURE}"),
    (rf"(?:[إا]ذا|لو)\s+(?:كنت\s+)?تحتاج\s+(?:إلى\s+)?{_FEATURE}(?=$|[,،]|\s+ف)",
     rf"(?:أنا\s+)?[أان]حتاج\s+(?:إلى\s+)?{_FEATURE}"),
    (rf"\b(?:(?:aber\s+)?nur\s+)?(?:wenn|falls|sofern)\s+(?:du|sie)\s+{_DE}\s+(?:brauchst|brauchen|benötigst|benötigen)\b",
     rf"(?:ich|wir)\s+(?:brauche[n]?|benötige[n]?)\s+{_DE}"),
))
_TERMS = lex.pattern(r"기능|機能|功能|^(?:a|an|the)\s+|\s+")
_SEPARATOR = " \t,，、،:"


def _requirements(query: str) -> set[str]:
    supplied = set()
    for clause in re.split(r"[,.!。;，、،؛\n]+|(?<!\s)\s+(?=ควร)|(?<=[?؟？])", query):
        if _NEGATION.search(clause) or _QUESTION.search(clause):
            continue
        for _, given in _REQUIREMENTS:
            if match := given.fullmatch(clause.strip()):
                supplied.add(_TERMS.sub("", match[1]).casefold())
    return supplied - {""}


def _advice(supplied: set[str], text: str) -> str:
    """Keep the main clause only when the question establishes the premise."""
    if not supplied:
        return ""
    for when, _ in _REQUIREMENTS:
        if match := when.search(text):
            before = text[:match.start()].strip(_SEPARATOR)
            after = text[match.end():].strip(_SEPARATOR)
            if (before and after) or _NEGATION.search(match[0]):
                return ""
            if _TERMS.sub("", match[1]).casefold() in supplied:
                return after or before
    return ""


def scoped_verdict(query: str, answer: str, visible: Callable[[str], str],
                   read: Callable[[str, str], Decision]) -> Decision | None:
    """Mask inapplicable advice before the usual target and speaker resolution."""
    if not (_WHEN.search(answer) or (_TASK.search(answer) and _ACTION.search(answer))):
        return None
    q = _target_text(query, visible(query))
    if _purpose(q) is Purpose.GENERATE:
        return None
    masked = _target_text(answer, visible(answer))
    proposal = _selection(q.rstrip("?？؟ "))
    if proposal and proposal.task != "which" and not _PROPOSAL.search(q):
        proposal = None
    supplied = _requirements(q)
    labels: dict[str, Span] = {}
    passages = []
    previous_condition = unresolved = False
    for left, right, ending in _parts(masked, _BREAK):
        text = masked[left:right].strip()
        if not text:
            continue
        alternative = previous_condition and _OTHERWISE.match(text)
        previous_condition = False
        if alternative:
            # An unknown premise does not make its opposite true.
            passages.append((Span("answer", left, right), ""))
            continue
        conditional = _WHEN.search(text)
        if not conditional and not (proposal and _TASK.search(text) and _ACTION.search(text)):
            continue
        profile = _language(text, q)
        if profile and profile.generate.search(q):
            return None
        if conditional:
            if profile:
                if not (_LOCAL_REQUIREMENT.search(text) and profile.conditional.search(profile.personal_choice.sub(" ", text))):
                    continue
            elif not (_WHEN.search(lex.PERSONAL_FRAME.sub(" ", text)) and (
                lex.PURCHASE_ADVICE.search(text) or lex.ACTION.search(text)
                or _RECOMMENDATION.search(text) or re.search(r"\b(?:know|tell)\s+if\b", text, re.I)
            )):
                continue
        reported = profile.reported.search(text) if profile else lex.ATTRIBUTION.search(text)
        uncertain = profile.uncertain.search(text) if profile else lex.UNKNOWN.search(text)
        start = left + masked[left:right].index(text)
        span = Span("answer", start, start + len(text))
        advice = ""
        if not (reported or uncertain or _QUESTION.search(ending)):
            if conditional:
                advice = _advice(supplied, text)
                previous_condition = True
                unresolved |= not advice
            elif label := _restricted(proposal, text):
                labels.setdefault(label, span)
        passages.append((span, advice))
    if not passages:
        return None

    remainder = list(answer)
    premise_spans_by_advice_start = {}
    for span, advice in passages:
        remainder[span.start:span.end] = " " * (span.end - span.start)
        if advice:
            start = masked.index(advice, span.start, span.end)
            remainder[start:start + len(advice)] = answer[start:start + len(advice)]
            premise_spans_by_advice_start[start] = span
    decision = read(query, "".join(remainder))
    if unresolved and not labels and decision.reason in {"author_assessment", "factual_response"}:
        return Decision(None, "insufficient_context", ())
    if decision.label in {"positive", "negative"} or not labels:
        evidence = tuple(premise_spans_by_advice_start.get(s.start, s) for s in decision.spans)
        return replace(decision, spans=evidence)
    if len(labels) > 1:
        return Decision("neutral", "balanced_assessment", tuple(labels.values()))
    label, span = next(iter(labels.items()))
    reasons = {"positive": "direct_recommendation", "negative": "direct_rejection", "neutral": "procedural_response"}
    return Decision(label, reasons[label], (span,))
