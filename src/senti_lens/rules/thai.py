from __future__ import annotations

import re
from dataclasses import dataclass


_WITHHOLD = (0, frozenset())
_PAST_FACT = (1, frozenset({"neutral"}))
_SUPPORT = (3, frozenset({"positive"}))
_REJECT = (3, frozenset({"negative"}))

_CORE = r"(?:สั่งซื้อ|ซื้อ|จอง|เลือก|เช่า|สั่ง|ทดลองใช้|ทดลอง|ลองใช้|ลอง|ใช้งาน|ใช้|สมัคร|ติดตั้ง|อ่าน|ดู)"
_ACTION = (
    rf"(?:{_CORE}|ขาย|ส่ง(?!คืน)|รับ|ย้าย|คืน|โอน|เลื่อน|ยกเลิก|เริ่ม|หยุด|เปลี่ยน|ซ่อม|"
    r"เปิด(?!ตัว)|ปิด|เก็บ|ไป|รอ|ออก|ต่ออายุ|ต่อสัญญา|ต่อสมาชิก)"
)
_PAY = r"(?:เสีย|จ่าย|ควัก|ใช้)(?:เงิน|ตังค์)(?:เพิ่ม)?(?:เพื่อ)?"
_NOW = r"(?:ตอนนี้|เดี๋ยวนี้|ทันที|วันนี้|คืนนี้|ตอนนี้เลย|ตอนนี้ทันที|ช่วงนี้)"
_PAST = r"(?:เมื่อวาน(?:นี้)?|เมื่อเช้า|เมื่อคืน|เมื่อกี้|เมื่อวันก่อน|ก่อนหน้านี้|ครั้งที่แล้ว|(?:ปี|เดือน|สัปดาห์)ที่แล้ว)"
_QUESTION = re.compile(rf"(?:ควร|แนะนำให้|น่า|จะ|เคย|ได้)(?:ไป|กด|สั่ง)?(?P<verb>{_PAY}|{_ACTION})")
_ANY_VERB = re.compile(rf"{_PAY}|(?<!ผู้)(?<!จำ)(?<!ก)(?<!ค){_ACTION}")
_LAST_REQUEST = re.compile(r"(?:ดีไหม|ดีมั้ย|เลยไหม|หรือยัง|หรือเปล่า|จะเอาไหม)")
_ASKS_ACTION = re.compile(r"ควร|แนะนำ|ถ้า(?:หาก)?เป็นคุณ|คุณจะ|(?:เลย|ดี|ได้)(?:ไหม|มั้ย|ปะ|หรือไม่|หรือเปล่า)|น่า(?:ซื้อ|ลอง|ใช้)")
_ASKS_HISTORY = re.compile(rf"{_PAST}|เคย|หรือยัง|แล้ว(?:ใช่)?(?:ไหม|หรือเปล่า)|ได้{_ACTION}.{{0,40}}หรือเปล่า")
_AMBIGUOUS = re.compile(rf"หรือ(?!เปล่า|ไม่|ยัง|ครับ|คะ|$)|(?:อัน|ตัว|รุ่น|เล่ม|ห้อง|ร้าน|คัน|ที่)ไหน|วิธี{_ACTION}|{_ACTION}.{{0,32}}(?:อย่างไร|ยังไง)")
_SPEAKER = r"(?:ดิฉัน|ฉัน|ผม|เรา)(?:เอง)?(?:ก็|ว่า|คิดว่า|มองว่า)?"
_PARTICLE = r"(?:นะ|เถอะ|เถิด|สิ)?(?:ครับ(?:ผม)?|ค่ะ|คะ|จ้ะ|จ้า)?"
_ECHO = re.compile(
    rf"(?:{_SPEAKER})?(?:(?P<delay>อย่าเพิ่ง|ยังไม่ควร)|(?P<no>ไม่(?:ต้อง|ควร)?|อย่า|ห้าม))?(?P<phrase>[ก-๛]{{2,18}}?)"
    rf"(?P<done>แล้ว)?(?P<urge>เลย|เถอะ|สิ|ดีกว่า)?{_PARTICLE}"
)
_NON_ACTION = re.compile(r"^(?:ดี|ได้|ครับ|ค่ะ|คะ|ใช่|โอเค|ยัง|แล้ว|มี|เป็น|ที่|ราคา|คุณภาพ|เพราะ|ถ้า|กรณี|ไม่|อย่า|เคย|ควร)")
_LATER = re.compile(rf"(?:ไว้)?(?:พรุ่งนี้|วันหลัง|ตอนบ่าย|บ่าย|เย็นนี้|สัปดาห์หน้า|เดือนหน้า)ค่อย(?P<act>[ก-๛]{{2,16}}?){_PARTICLE}")
_DELAY = r"(?:อย่า(?:เพิ่ง|พึ่ง|เพิ่งรีบ|รีบ)|ยังไม่(?:ควร|ต้อง|น่า|อยาก)?|ไม่(?:ต้อง|ควร)รีบ)"
_DECLINE = r"(?:อย่า|ห้าม|ไม่(?:ควร|ต้อง|น่า|อยาก|คิดว่า(?:ควร|จะ)|ขอ)?|ไม่แนะนำ(?:ให้)?)"
_REPLY = re.compile(
    rf"(?:{_NOW})?(?P<when>{_PAST})?(?:{_SPEAKER})?(?:ก็|คง)?"
    r"(?P<intent>ตั้งใจจะ|ตัดสินใจ(?:ว่า)?จะ|เลือกที่จะ|อยาก|จะ|ขอ)?"
    r"(?P<advise>แนะนำ(?:ว่า)?(?:ให้)?|ควร|อย่าลืม)?"
    rf"(?:(?P<delay>{_DELAY})|(?P<decline>{_DECLINE})|(?P<history>(?:ยัง)?(?:ไม่)?(?:ได้|เคย)))?"
    rf"(?:ไป|กด|รีบ|ตัดสินใจ)?(?:{_PAY})?(?P<verb>{_ACTION})"
    rf"(?P<object>[^,，.!?;\n]{{0,56}}?)(?P<repeat>อีก(?:ครั้ง|รอบ)?|ซ้ำ)?(?:{_NOW})?"
    rf"(?P<completed>(?:ไป|มา)?แล้ว(?:เมื่อวัน[ก-๛]{{2,10}})?|{_PAST})?(?P<directive>ได้เลย|เลย|แน่นอน|ดีกว่า)?{_PARTICLE}"
)
_DEICTIC = re.compile(r"(?:อัน|ตัว|รุ่น|เครื่อง|เล่ม|คัน|ชิ้น|คู่|ชุด|ใบ|ที่|แบบ|เรื่อง|ร้าน|ห้อง|แห่ง|เรือน|ดวง|จาน|แผน|รูป|ภาพ)?(?:นี้|นั้น)|มัน")
_EXCLUDE = re.compile(
    rf"(?:{_SPEAKER})?(?:ขอให้|ขอ|ควร|แนะนำให้)?(?:ตัด(?P<cut>[ก-๛]{{2,32}}?)ออก|ไม่เอา(?P<drop>[ก-๛]{{2,32}}?))"
    rf"(?:เลย|ดีกว่า)?{_PARTICLE}"
)
_SPLIT = re.compile(rf"แยก(?P<act>[ก-๛]{{2,12}}?)(?:กัน)?(?:เลย|ดีกว่า|เถอะ){_PARTICLE}")
_ONE = re.compile(rf"อย่า(?:รวม|ใส่|เก็บ)(?:ไว้)?(?P<place>[ก-๛]{{2,12}}?)เดียว(?:เลย)?{_PARTICLE}")
_ALL_AT_ONCE = re.compile(
    rf"อย่า(?P<act>[ก-๛]{{2,12}}?)(?P<scope>ทีเดียว|ในครั้งเดียว|พร้อมกัน)(?:หมด)?(?:เลย)?{_PARTICLE}(?:เดี๋ยว.*)?"
)
_RENEWAL = re.compile(r"ต่อ(?:อายุ|บัตร|สมาชิก|สัญญา)")
_SKIP_RENEWAL = re.compile(rf"ไม่(?:ต้อง|ควร|ขอ)?ต่อ(?:อายุ|บัตร|สมาชิก|สัญญา)?ดีกว่า{_PARTICLE}$")
_SUBSET = re.compile(rf"(?P<verb>เปลี่ยน|ส่ง|ย้าย|เก็บ|ซ่อม|เปิด|ปิด)เฉพาะ(?P<part>[ก-๛]{{2,24}}?)(?:ก็พอ|เท่านั้น){_PARTICLE}")
_WHOLE = re.compile(r"ทั้ง(?:หมด|บ้าน|ชั้น|กลุ่ม|ชุด|อาคาร|แผนก|ระบบ|โครงการ)")
_WAIT = re.compile(rf"(?:{_SPEAKER})?(?:จะ|ขอ|แนะนำให้)?รอ(?:ให้ราคาลด(?:ลง)?|อีกหน่อย|ไป)?ก่อน{_PARTICLE}")
_READINESS = re.compile(r"(?:เลย)?ได้หรือยัง")
_MORE_PRACTICE = re.compile(
    rf"(?:ให้|ควรให้|แนะนำให้)(?:ฝึก|ซ้อม|ดู|ฟัง|เรียนรู้)[ก-๛ๆ]{{1,32}}?"
    rf"(?:ไป)?อีก(?:สัก)?(?:หนึ่ง|สอง|สาม|หลาย|ไม่กี่|[0-9๐-๙]+)(?:วัน|สัปดาห์|เดือน)ก่อน(?:ดีกว่า)?{_PARTICLE}"
)
_BLOCKED = re.compile(rf"อย่า(?!ง)|{_DELAY}|(?:ไม่ได้|ไม่เคย|เคย|เพิ่ง){_ACTION}|ไม่คิดว่า")
_ALIAS = {"สั่งซื้อ": "ซื้อ", "ใช้งาน": "ใช้", "ทดลอง": "ลอง", "ทดลองใช้": "ลองใช้",
          "ต่ออายุ": "ต่อ", "ต่อสัญญา": "ต่อ", "ต่อสมาชิก": "ต่อ"}
_FEATURE_TYPE = r"(?:ตัวอักษร|อักษร|ภาษา|ฟอนต์|ระบบ)"
_REQUIRED = re.compile(
    rf"(?:{_FEATURE_TYPE}|ใช้เฉพาะ)([ก-๛A-Za-z0-9-]{{2,24}}?)(?=เท่านั้น|อย่างเดียว)"
    rf"|(?<!ไม่)(?:จำเป็นต้องใช้|ต้องการ|ต้องรองรับ|ต้องมี){_FEATURE_TYPE}?(.{{2,32}}?)"
    r"(?=เท่านั้น|อย่างเดียว|ควร|[.,?]|$)"
)
_MISSING = re.compile(
    rf"[^,，.!?;\n]{{0,36}}?(?:ไม่มี|ไม่รองรับ|ขาด){_FEATURE_TYPE}?"
    rf"([ก-๛A-Za-z0-9-]{{2,24}}?)(?:สัก(?:แบบ|ตัว|อย่าง))?(?:เลย)?{_PARTICLE}\s*$"
)


def _verb(word: str) -> str:
    return "ซื้อ" if re.fullmatch(_PAY, word) else _ALIAS.get(word, word)


@dataclass(frozen=True)
class Request:
    question: str
    focus: str
    verb: str
    proposal: bool
    historical: bool
    immediate: bool
    ambiguous: bool
    required: str

    @classmethod
    def read(cls, query: str, multiple_names: bool) -> Request:
        q = re.sub(r"\s+", "", query)
        direct = _QUESTION.search(q)
        focus = next((part for part in reversed(query.split()) if _LAST_REQUEST.search(part)), "")
        action = _RENEWAL.match(focus) or _ANY_VERB.search(focus) or _ANY_VERB.search(q)
        verb = _verb(direct["verb"] if direct else action[0] if action else "")
        proposal = bool(_ASKS_ACTION.search(q))
        need = _REQUIRED.search(q) if proposal else None
        return cls(q, focus, verb, proposal, bool(not proposal and _ASKS_HISTORY.search(q)),
                   bool(re.search(rf"{_NOW}|เลย(?:ดี)?(?:ไหม|มั้ย)", q)),
                   multiple_names or bool(_AMBIGUOUS.search(q)), (need[1] or need[2]) if need else "")

    def explains_delay(self, clause: str, sentence: str, stop: int) -> bool:
        if self.required and not self.immediate and re.search(_DELAY, clause):
            missing = _MISSING.fullmatch(sentence, stop)
            return bool(missing and missing[1] == self.required)
        return False

    def _echo(self, text: str) -> tuple[int, frozenset[str]] | None:
        if self.ambiguous or not (self.proposal or self.historical):
            return None
        match = _ECHO.fullmatch(text)
        if not match or _NON_ACTION.match(match["phrase"]):
            return None
        phrase = match["phrase"]
        if phrase == "ต่อ" and not _RENEWAL.search(self.question):
            return None
        if phrase not in self.question:
            return None
        anchored = re.search(r"(?:ควร|แนะนำให้|คุณจะ|เคย|คุณได้)" + re.escape(phrase), self.question)
        instruction = match["no"] in {"ไม่ต้อง", "ไม่ควร", "อย่า", "ห้าม"} or match["delay"]
        if not (anchored or phrase == self.verb or (self.focus.startswith(phrase) and instruction)):
            return None
        if match["delay"]:
            return _REJECT if self.immediate and self.proposal else _WITHHOLD
        if self.historical and not match["urge"]:
            return _PAST_FACT
        if match["done"] or not self.proposal:
            return _WITHHOLD
        return _REJECT if match["no"] else _SUPPORT

    def _alternative(self, text: str) -> tuple[int, frozenset[str]] | None:
        if exclusion := _EXCLUDE.fullmatch(text):
            obj = exclusion["cut"] or exclusion["drop"]
            aligned = obj in self.question or obj in {"ตัวนี้", "อันนี้", "มัน"}
            if _DEICTIC.fullmatch(obj):
                aligned |= obj.removesuffix("นี้").removesuffix("นั้น") in self.question
        elif split := _SPLIT.fullmatch(text):
            aligned = split["act"] + "รวม" in self.question
        elif single := _ONE.fullmatch(text):
            aligned = bool(re.search(re.escape(single["place"]) + r"[ก-๛]{0,12}เดียว", self.question))
        elif bulk := _ALL_AT_ONCE.fullmatch(text):
            aligned = bool(re.search(re.escape(bulk["act"]) + r"[ก-๛]{0,16}" + bulk["scope"], self.question))
        else:
            return None
        return _REJECT if aligned and self.proposal and not self.ambiguous else _WITHHOLD

    def assess(self, clause: str, *, missing_requirement: bool) -> tuple[int, frozenset[str]] | None:
        text = re.sub(r"\s+", "", clause).strip(",，:：")
        if _READINESS.search(self.question) and _MORE_PRACTICE.fullmatch(text):
            return _REJECT if self.verb and self.verb in text and not self.ambiguous else _WITHHOLD
        alternative = self._alternative(text)
        if alternative is not None:
            return alternative
        subset = _SUBSET.fullmatch(text)
        if subset and _WHOLE.search(self.question) and subset["verb"] in self.question:
            if subset["part"] in self.question and not (self.ambiguous or self.historical):
                return _REJECT
            return _WITHHOLD
        if self.proposal and self.immediate and not self.ambiguous:
            later = _LATER.fullmatch(text)
            if later and later["act"] in self.question:
                return _REJECT
        if _SKIP_RENEWAL.search(text):
            if not self.ambiguous and not self.historical and _RENEWAL.search(self.question):
                return _REJECT
            return _WITHHOLD
        if _WAIT.fullmatch(text):
            return _REJECT if self.proposal and self.immediate and not self.ambiguous else _WITHHOLD
        reply = _REPLY.fullmatch(text)
        if not reply:
            if self.historical and re.match(rf"(?:{_PAST})?(?:เลื่อน|ย้าย|เปลี่ยน)จาก.+(?:ไป|มา|เป็น)", text):
                return _PAST_FACT
            echo = self._echo(text)
            if echo is not None:
                return echo
            if _BLOCKED.search(text) and _ANY_VERB.search(text):
                return _WITHHOLD
            return None
        action, obj = _verb(reply["verb"]), reply["object"]
        if not self.historical and not self.proposal and not re.fullmatch(_CORE, reply["verb"]):
            return None
        if action in {"ใช้", "ดู"} and obj.startswith(("เวลา", "ดี", "ได้ดี", "ไม่ดี", "แย่")):
            return None
        if not self.proposal and not self.historical and obj.startswith(("จบแล้ว", "เสร็จแล้ว")):
            return None
        if self.ambiguous:
            return _WITHHOLD
        if self.verb and action != self.verb and not (self.historical and action in self.question):
            return self._echo(text) or _WITHHOLD
        if action == "เลื่อน" and obj.startswith("ไป"):
            obj = obj.removeprefix("ไป")
        if action == "ลอง" and obj.endswith("ดู") and obj != "ดู":
            obj = obj.removesuffix("ดู")
        if obj and obj not in self.question and not _DEICTIC.fullmatch(obj):
            if self.historical and reply["completed"] and obj in {"ให้", "ให้ครบ", "ครบ", "เรียบร้อย"}:
                return _PAST_FACT
            if obj.endswith("อื่น") and not reply["delay"]:
                return None
            return _WITHHOLD
        if self.historical and not (reply["advise"] or reply["intent"] or reply["delay"]):
            return _PAST_FACT
        if self.historical or reply["history"] or reply["completed"] or reply["when"]:
            return _WITHHOLD
        if reply["delay"]:
            return _REJECT if self.proposal and (self.immediate or missing_requirement) else _WITHHOLD
        explicit = (reply["advise"] or reply["intent"] or reply["directive"] or reply["repeat"]
                    or reply["decline"] not in {None, "ไม่"})
        if not (self.proposal and self.verb) and not explicit:
            return _WITHHOLD
        return _REJECT if reply["decline"] else _SUPPORT
