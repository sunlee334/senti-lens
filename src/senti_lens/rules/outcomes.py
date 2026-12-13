from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ..data import Decision, Span
from . import lexicon as lex
from .arabic_thai import TH
from .multilingual import _QUESTION, _ids, _language, _parts, _target_text
from .reply_purpose import Purpose, _purpose
from .scope import _BREAK, _NEGATION, _WHEN


@dataclass(frozen=True)
class _Alternatives:
    change: re.Pattern
    keep: re.Pattern


_DEVICE = _Alternatives(
    lex.pattern(r"""
        \b(?:replace|swap|trade\s+in|switch\s+(?:from|to)|(?:aus)?tauschen|ersetzen|umsteigen|wechseln)\b
        |교체|바꿀|갈아탈|바꾸는|เปลี่ยน|[أا]ستبدل|استبدال|買い[替換]え|乗り換え|交換|[换換](?:成|新|掉|[为為])|更[换換]
    """),
    lex.pattern(r"""
        \b(?:keep|stick\s+with|continue\s+using|behalten|weiter(?:hin)?\s*(?:be)?nutzen|weiterverwenden)\b
        |(?:그대로|계속)\s*(?:쓸|쓰|사용|이용|둘)|ใช้[^,?!\n]{1,40}ต่อ|ต่อด้วย[^,?!\n]{1,32}เดิม|[أا](?:ستمر\s+في\s+استخدام|حتفظ\s+ب)
        |使い続け|そのまま使|[继繼][续續](?:使)?用|沿用
    """),
)
_TERM = _Alternatives(
    lex.pattern(r"""
        \b(?:renew|extend|verlängern|erneuern)\b|갱신|연장|재구독|ต่อ(?:อายุ|สมาชิก|สัญญา)
        |[أا]جدد|تجديد|更新|延長|[续續](?:[费費]|[约約]|[订訂]|期|[会會][员員])
    """),
    lex.pattern(r"""
        \b(?:expire|lapse|cancel|stop\s+renewing|auslaufen|ablaufen|kündigen|beenden)\b|만료|해지|구독\s*중단
        |หมดอายุ|ยกเลิก|(?:ي|ت)نتهي|[أا]لغي|解約|終了|失効|期限切れ|[满滿]了|到期|[过過]期|取消[订訂][阅閱]
    """),
)
_TIER = _Alternatives(
    lex.pattern(r"""
        \b(?:paid|premium|annual|yearly|monthly|pro)\s+(?:plan|tier|version|subscription|package)\b
        |\b(?:kostenpflichtig\w*|bezahlt\w*|Premium[- ]?(?:Tarif|Abo|Version)|Jahresabo)\b|유료|연간\s*(?:요금제|구독)
        |(?:แพ็กเกจ|แพ็คเกจ|แผน|เวอร์ชัน|แบบ)(?:แบบ)?(?:เสียเงิน|จ่ายเงิน|พรีเมียม|รายปี|รายเดือน|โปร)
        |المدفوع|السنوي|有料|年間プラン|付[费費]|收[费費]版|年[费費][会會][员員]
    """),
    lex.pattern(r"""
        \bfree\s+(?:plan|version|tier|package|account)\b|\b(?:kostenlos|gratis)\w*\b
        |무료|ฟรี|المجان|無料|免[费費]
    """),
)
_MONEY = _Alternatives(
    lex.pattern(r"""
        \b(?:buy|purchase|order|spend|pay\s+for|kaufen|bestellen|bezahlen)\b|살까|사도|구매|구입|주문
        |ซื้อ|จ่ายเงิน|[أا]شتري|شراء|購入|[买買](?!い[替換]え)
    """),
    lex.pattern(r"""
        \b(?:save|keep|hold\s+on\s+to)\s+(?:the|my|our|your|that|this)\s+(?:money|cash)\b|\bGeld\s+sparen\b
        |돈[을은]?\s*(?:아낄|아끼|모을|남길)|เก็บเงิน|[أا]حتفظ\s+بمالي|[أا]وفر\s+(?:المال|مالي)
        |お金を(?:取ってお|貯め|残|節約)|省下|把.{0,6}[钱錢](?:存|留)
    """),
)
_PROPOSAL = lex.pattern(r"""
    (?:^|[.!?])\s*(?:should|shall|would|could)\s+(?:i|we|you)\b|^\s*(?:soll(?:te)?\s+ich|soll(?:t)?en\s+wir|würdest\s+du)\b
    |(?:까(?:요)?|해야\s*하나요|나을까요|어떨까요)\s*[?？]?$|ควร|ดีไหม|ไหม|هل\s|べき|ほうがいい|方がいい|[该該]|要不要
""")
_DUAL = lex.pattern(r"""
    \b(?:both|together|alongside|simultaneously|beide\w*|gleichzeitig|parallel|also\s+(?:buy|use))\b
    |둘\s*다|둘\s*모두|함께|병행|동시에|ทั้งสอง|ทั้งคู่|ควบคู่|พร้อมกัน|ซื้อ.{0,24}ใหม่ด้วย
    |كلاهما|كليهما|الاثنين|معا|両方|併用|同時|同时|一起|[两兩]台|[两兩]部|[还還]是.{1,14}[?？]
""")
_MULTIPLE = lex.pattern(r"\b(?:or|and|oder|und)\b|아니면|또는|หรือจะ|または|或者|(?:أو|أم)\s")
_OBJECT = lex.pattern(r"""
    \b(?:replace|swap|switch\s+from|renew|extend|keep(?:\s+using)?)\s+([\w -]{1,72}?)
    (?=\s+(?:with|for|to|on|in|of|today|now|tomorrow|next)\b|[?.!]|$)
""")
_PLAN_ACTION = lex.pattern(r"""
    \b(?:upgrade|subscribe|sign\s+up|stay|remain|use|bleiben|abonnieren|buchen)\b
    |전환|가입|업그레이드|สมัคร|อัปเกรด|ใช้|[أا](?:نتقل|بقى|شترك)|切り替え|移行|契約|升[级級]|[转轉]到
""")
_DEFER = Decision(None, "insufficient_context", ())


def _proposed(query: str, subject: str) -> dict[_Alternatives, bool]:
    if not _PROPOSAL.search(query) or _NEGATION.search(query) or _MULTIPLE.search(query) or _DUAL.search(query):
        return {}
    premise = re.sub(r"ถ้าใช้(?:แค่|เฉพาะ)", "", lex.PERSONAL_FRAME.sub("", query))
    if _WHEN.search(premise) or len(set(_ids(subject))) > 1:
        return {}
    proposed = {}
    for pair in (_TERM, _MONEY, _DEVICE, _TIER):
        change, keep = bool(pair.change.search(query)), bool(pair.keep.search(query))
        if change and keep:
            return {}
        if pair is _TIER and not (proposed or _PLAN_ACTION.search(query)):
            continue
        if change != keep:
            proposed[pair] = change
    return proposed


_EN_NOUN = r"(?:(?:the|my|our|your|this)\s+)?(?:it|this|([\w-]+(?:\s+[\w-]+){0,2}))"
_EN = r"(?:(?:I|we)(?:['’](?:d|ll)|\s+(?:would|will))\s+|you\s+should\s+)?(?:just\s+|rather\s+)?"
_KO = r"(?:(?:저는|나는|전|난|제가|내가)\s*)?"
_WILL = r"(?:겠(?:습니다|어요|다)|세요|십시오)"
_TH = r"(?:(?:ผม|ฉัน|ดิฉัน|เรา)(?:เอง)?(?:ก็|ยังคง|คง|ขอ)?จะ|(?:ขอ)?แนะนำให้|ควร)"
_AR = r"(?:س|سوف\s+)"
_JA = r"(?:(?:私|僕|自分)は)?"
_ZH = r"我(?:自己)?(?:[还還]是)?(?:[会會]|[决決]定|打算|[宁寧][愿願])"
_DE = r"(?:(?:ich\s+(?:würde|werde)|(?:würde|werde)\s+ich|wir\s+(?:würden|werden))\s+)(?:lieber\s+)?"
_DE_NOUN = r"(?:(?:mein|dein|ein)\w*|das|die|den|der)\s+"
_KO_USE = rf"(?:쓰|사용하|이용하|유지하){_WILL}|(?:쓸|사용할)래요?"
_TH_END = r"(?:ไป)?(?:ดีกว่า|แทน|เลย|เถอะ)?(?:นะ)?(?:ครับ|ค่ะ|คะ)?"

_KEEP = lex.pattern(rf"""
    {_EN}(?:keep(?:\s+using)?|continue\s+using|stick\s+with|stay\s+with)\s+
        (?:the\s+one\s+I\s+(?:already\s+)?have|(?:my|the|your|our)\s+(?:current|existing|original|old|present)\s+
        (?:one|([\w-]+(?:\s+[\w-]+){{0,2}}?)))
    |{_EN}(?:keep(?:\s+using)?|continue\s+using|stick\s+with)\s+it
    |{_EN}(?:keep\s+using|continue\s+using|stick\s+with)\s+([a-z0-9_-]+)
    |{_KO}(?:(?:지금|현재)\s*(?:쓰는|사용하는|사용\s*중인)|기존(?:의)?|원래|지금의|현재의)\s*
        (?:것|거|걸|([\w-]+?))[을를은는]?\s*(?:계속|그대로)?\s*(?:{_KO_USE})
    |(?:(?:กับ|สำหรับ)การใช้งานแบบนี้)?(?:{_TH}|(?:ผม|ดิฉัน|ฉัน)(?:ขอ)?เก็บเงินไว้แล้ว|(?:ผม|ดิฉัน|ฉัน)ขอ)?
        (?:ยัง)?ใช้(?:ของ|ตัว|คู่|เครื่อง|([ก-๙a-z0-9_-]{{1,32}}?))(?:เดิม|เก่า|ปัจจุบัน)ต่อ{_TH_END}
    |{_AR}[أا](?:ستمر\s+في\s+استخدام\s+|حتفظ\s+ب)([ء-ي\w-]+)\s+(?:الحالي|القديم)(?:ة)?
    |{_JA}(?:今の|現在の|今使っている|これまでの|手元の|今までの)(?:まま|(?:もの|([\wー-]+?))を(?:そのまま)?)(?:使い続け|使い|使っていき)ます
    |{_ZH}(?:[继繼][续續](?:使)?用|沿用)(?:原[来來先]的|[现現]在的|目前的|[旧舊]的?|[现現]有的)([\w-]+)?
    |{_DE}{_DE_NOUN}(?:bisherig|alt|aktuell|vorhanden|jetzig|derzeitig)\w*\s+([\w-]+)\s+
        (?:behalten|weiter(?:hin)?\s*(?:be)?nutzen|weiter\s*verwenden)
""")
_EXPIRE = lex.pattern(rf"""
    {_EN}(?:let\s+{_EN_NOUN}\s+(?:expire|lapse|run\s+out)|(?:cancel|stop\s+renewing)\s+{_EN_NOUN})
    |{_KO}(?:([\w-]+?)[을를은는이가]?\s*)?(?:만료(?:되도록\s*두|되게\s*두|시키)|해지하|중단하){_WILL}
    |{_TH}(?:ปล่อยให้([ก-๙a-z0-9_-]{{1,24}})?หมดอายุ|ยกเลิก(?:การ)?([ก-๙a-z0-9_-]{{1,24}}?)){_TH_END}
    |{_AR}[أا](?:ترك(?:ه|ها|\s+([ء-ي\w-]+))\s+[يت]نتهي|لغي\s+([ء-ي\w-]+))
    |{_JA}(?:([\wー-]+?)を)?(?:解約し|終了し|失効させ|期限切れにし)ます
    |{_ZH}(?:[让讓](?:它|([\w-]+?))?(?:自然)?(?:到期|[过過]期)|取消[订訂][阅閱])
    |{_DE}(?:es|ihn|sie|{_DE_NOUN}([\w-]+))\s+(?:(?:aus|ab)laufen\s+lassen|kündigen|beenden)
""")
_FREE = lex.pattern(rf"""
    {_EN}(?:stay\s+on|stick\s+with|keep(?:\s+using)?|continue\s+using|remain\s+on)\s+
        (?:the|my|your)\s+free\s+(?:version|plan|tier|account|package)
    |{_KO}무료\s*(?:플랜|버전|요금제|서비스|계정|등급)[을를은는]?\s*(?:계속|그대로)?\s*(?:{_KO_USE})
    |{_TH}ใช้(?:แพ็กเกจ|แพ็คเกจ|แผน|เวอร์ชัน|แบบ)(?:แบบ)?ฟรีต่อ{_TH_END}
    |{_AR}[أا](?:بقى\s+على|ستمر\s+في\s+استخدام)\s+(?:الخطة|النسخة|الباقة|الاشتراك)\s+المجاني(?:ة)?
    |{_JA}無料(?:版|プラン)(?:を(?:そのまま)?(?:使い続け|使い|継続し)|のままにし)ます
    |{_ZH}[继繼][续續](?:使)?用免[费費](?:版|方案|[计計][划畫]|套餐)
    |{_DE}(?:bei(?:m|\s+der)\s+(?:kostenlosen|Gratis)\s+(?:Tarif|Abo|Version|Plan)\s+bleiben|
        (?:die|den|das)\s+kostenlose[n]?\s+(?:Tarif|Abo|Version|Plan)\s+weiter\s*(?:be)?nutzen)
""")
_SAVE = lex.pattern(rf"""
    {_EN}(?:save|keep|hold\s+on\s+to)\s+(?:the|my|your|our|that|this)\s+(?:money|cash)
        (?:\s+in\s+(?:my|your|our)\s+pocket)?
    |{_KO}(?:그\s*)?돈[을은]?\s*(?:아끼|모으|남겨\s*두|저축하){_WILL}
    |{_TH}(?:เก็บเงิน(?:ก้อนนี้)?ไว้|ประหยัดเงิน){_TH_END}
    |{_AR}[أا](?:حتفظ\s+ب(?:مالي|المال|النقود)|وفر\s+(?:مالي|المال|النقود))
    |{_JA}(?:その)?お金を(?:取っておき|貯め|残し|節約し)ます
    |{_ZH}(?:省下[这這那]?[笔筆]?[钱錢]|把[这這那]?[笔筆]?[钱錢](?:存起[来來]|留[着著]))
    |{_DE}(?:(?:mir\s+)?(?:das|mein)\s+Geld\s+sparen|mein\s+Geld\s+behalten)
""")

_REPLACE = lex.pattern(rf"""
    {_EN}replace\s+{_EN_NOUN}|{_KO}(?:([\w-]+?)[을를]\s*)?교체하{_WILL}
    |{_TH}เปลี่ยน([ก-๙a-z0-9_-]{{1,24}}?)ใหม่{_TH_END}|{_AR}[أا]ستبدل(?:ه|ها|\s+([ء-ي\w-]+))
    |{_JA}(?:([\wー-]+?)を)?買い替えます|{_ZH}更[换換]([\w-]+)
    |{_DE}(?:es|ihn|sie|{_DE_NOUN}([\w-]+))\s+(?:ersetzen|austauschen)
""")
_RENEW = lex.pattern(rf"""
    {_EN}(?:renew|extend)\s+{_EN_NOUN}|{_KO}(?:([\w-]+?)[을를]\s*)?(?:갱신|연장)하{_WILL}
    |{_TH}ต่ออายุ([ก-๙a-z0-9_-]{{1,24}}?)?{_TH_END}|{_AR}[أا]جدد(?:ه|ها|\s+([ء-ي\w-]+))
    |{_JA}(?:([\wー-]+?)を)?更新します|{_ZH}[续續](?:[费費]|[约約]|[订訂])
    |{_DE}(?:es|ihn|sie|{_DE_NOUN}([\w-]+))\s+(?:verlängern|erneuern)
""")
_CHOICES = (
    (_TIER, False, _FREE), (_MONEY, False, _SAVE),
    (_TERM, False, _EXPIRE), (_TERM, True, _RENEW),
    (_DEVICE, False, _KEEP), (_DEVICE, True, _REPLACE),
)
_POSSIBLE_COMMITMENT = lex.pattern(r"""
    \b(?:keep\s+it|keep\s+using|continue\s+using|stick\s+with|keep\s+the\s+one\s+I|keep\s+(?:my|the|your|our)\s+(?:current|old|existing|original|present)
        |expire|lapse|behalten|auslaufen|ablaufen)\b
    |(?:지금|현재)\s*(?:쓰는|사용)|기존|만료|(?:เดิม|เก่า|ปัจจุบัน)ต่อ|หมดอายุ|الحالي|القديم|[يت]نتهي|今の|使い続け|到期|[继繼][续續](?:使)?用
""")
_NOW = lex.pattern(r"\b(?:now|today|jetzt|heute)\b|지금|오늘|ตอนนี้|วันนี้|الآن|اليوم|今すぐ|今日|[现現]在|今天")
_FOR_NOW = lex.pattern(r"(?:\s+(?:for\s+now|today|now)|ตอนนี้|วันนี้|الآن|اليوم)$")
_LIMIT = lex.pattern(r"^(?:but\s+)?(?:only\s+if|unless|provided\s+that|aber\s+nur\s+wenn|แต่ถ้า|但只有|إلا\s+إذا)")
_EXPLICIT = lex.pattern(r"""
    \b(?:recommend|endorse|approve|oppose|advise|suggest|avoid|skip|empfehle|kaufe)\b
    |(?:^|would\s+|should\s+|['’]d\s+|(?:do\s+not|don['’]t|won['’]t|wouldn['’]t)\s+)(?:buy|purchase)\b
    |추천|권장|찬성|반대|사세요|사겠습니다|แนะนำ|ควรซื้อ|[أا]نصح|[أا]وصي|おすすめ|勧め|推[荐薦]|建[议議]
""")
_CLAUSE = re.compile(r"\s*(\S(?:.*\S)?)\s*", re.DOTALL)
_BOUNDARY = lex.pattern(rf"{_BREAK.pattern}|{TH['contrast']}")
_INSTEAD = lex.pattern(r"\s+instead$")
_SOFT_PUNCT = " \t,，、،:：-"


def _same_subject(query: str, match: re.Match) -> bool:
    for noun in match.groups():
        if not noun:
            continue
        if re.fullmatch(r"[a-zäöüß0-9 _-]+", noun, re.I):
            if not re.search(r"\b" + re.escape(noun) + r"\b", query, re.I):
                return False
            if not _PROPOSAL.search(query) and not query.casefold().endswith(noun.casefold()):
                return False
        elif re.fullmatch(r"[ء-ي]+", noun):
            stem = noun.removeprefix("ال").removesuffix("ي")
            if not stem or not re.search(rf"\b(?:ال)?{stem}ي?\b", query):
                return False
        elif noun.casefold() not in query.casefold():
            return False
    return True


def outcome_verdict(query: str, answer: str, visible: Callable[[str], str]) -> Decision | None:
    if not (_POSSIBLE_COMMITMENT.search(answer) or _DUAL.search(answer) or _TIER.keep.search(answer)
            or _MONEY.keep.search(answer) or _TERM.keep.search(answer)
            or _TERM.change.search(answer) or _DEVICE.change.search(answer)):
        return None
    q = _target_text(query, visible(query))
    masked = _target_text(answer, visible(answer))
    profile = _language(masked, q)
    if _purpose(q) is not Purpose.ASSESS or (profile and profile.generate.search(q)):
        return None
    original = obj[1] if (obj := _OBJECT.search(q)) else q
    proposal = _proposed(q, original)
    identifiers = set(_ids(original))
    revision = profile.correction if profile else lex.REVISION
    reported = profile.reported if profile else lex.ATTRIBUTION
    uncertain = profile.uncertain if profile else lex.UNKNOWN
    personal = profile.personal_choice if profile else lex.PERSONAL_FRAME
    choices: dict[str, Span] = {}
    blocked = explicit = correcting = report_lead = off_topic = False
    now = _NOW.search(q)
    for left, right, ending in _parts(masked, _BOUNDARY):
        clause = _CLAUSE.fullmatch(masked, left, right)
        if not clause or _QUESTION.search(ending):
            continue
        text = clause[1]
        if report_lead or reported.search(text):
            report_lead = text.endswith((":", "："))
            blocked |= bool(_POSSIBLE_COMMITMENT.search(text))
            continue
        if choices and (_LIMIT.match(text) or uncertain.search(text)):
            return _DEFER
        if identifiers and (names := set(_ids(text))):
            off_topic = not names <= identifiers
        if change := revision.match(text):
            correcting = True
            text = text[change.end():].lstrip(_SOFT_PUNCT)
            if not text:
                continue
        if frame := personal.match(text):
            text = text[frame.end():].lstrip(_SOFT_PUNCT)
        if now:
            text = _FOR_NOW.sub("", text).rstrip()
        if instead := _INSTEAD.search(text):
            text = text[:instead.start()]
            correcting = True
        for pair, new, pattern in _CHOICES:
            if not (match := pattern.fullmatch(text)):
                continue
            if off_topic or pair not in proposal or not _same_subject(original, match):
                blocked = True
                break
            if correcting:
                choices.clear()
                explicit = False
            label = "positive" if proposal[pair] == new else "negative"
            choices.setdefault(label, Span("answer", *clause.span(1)))
            break
        else:
            if _EXPLICIT.search(text):
                explicit = True
            elif proposal and (_DUAL.search(text) or _POSSIBLE_COMMITMENT.search(text)):
                blocked = True
        correcting = False
    if explicit:
        return None
    if not choices:
        return _DEFER if blocked else None
    if correcting or len(choices) != 1 or _DUAL.search(masked):
        return _DEFER
    label, span = next(iter(choices.items()))
    reason = "direct_recommendation" if label == "positive" else "direct_rejection"
    return Decision(label, reason, (span,))
