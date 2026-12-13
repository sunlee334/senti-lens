"""Surface forms used by the deterministic reader. Longer lexical units go first."""

import re


def pattern(source: str) -> re.Pattern[str]:
    return re.compile(source, re.IGNORECASE | re.VERBOSE)


_PAST_VIEW = pattern(r"""
    ^\s*(?: (?:저는\s*|제가\s*|나는\s*)?(?:예전에는|예전엔|처음엔|처음에는|당시에는|그때는|이전에는|전에는|한때는)
    | (?:at\s+first|initially|previously|originally|back\s+then)\b | (?:I|we)\s+used\s+to\b
    | (?:erst|früher|anfangs|zunächst|ursprünglich|am\s+Anfang)\s+(?:war|waren|wollte|dachte|fand|hielt|hatte|hätte|schien)\b
    | (?:以前は|当初は|最初は|前は|かつては|もともとは)
    | (?:我)?(?:原[来來先]|起初|一[开開]始|之前|以前|最初|[刚剛]才)(?:我|[觉覺]得|以[为為]|想|是|打算|[认認][为為])
    | (?:ตอนแรก|ทีแรก|เมื่อก่อน|แต่ก่อน|ในตอนแรก)(?=\s*(?:ผม|ฉัน|ดิฉัน|เรา|ว่า|คิด|ชอบ|แนะนำ|ไม่|อยาก|กะ))
    | (?:في\s+(?:البداية|السابق)|سابقا|أولا)\s+(?:كنت|ظننت|رأيت|اعتقدت|أردت)
    )
""")
_PRESENT_VIEW = pattern(r"""
    지금(?:은|이라면)|이제(?:는|와서)|결국|결론적으로
    | \b(?:now|today|these\s+days|nowadays|on\s+second\s+thought|in\s+the\s+end|jetzt|heute|inzwischen|mittlerweile)\b
    | 今は|今なら|結局|今では|[现現]在|目前|如今|最后|最終
    | ตอนนี้|สุดท้าย|แต่ตอนนี้|เดี๋ยวนี้
    | (?:^|\s)(?:الآن|حاليا|أما\s+الآن)
""")


def current_view_start(clause: str) -> int:
    past = _PAST_VIEW.match(clause)
    if not past:
        return 0
    current = _PRESENT_VIEW.search(clause, past.end())
    return current.start() if current else len(clause)


# Only asserted verb forms express the writer's stance. A vote count, an
# embedded question and a negated endorsement can all name the same position.
_ASSERT = r"(?:합니다|한다|해요|해|하지만|하겠습니다)"
_COPULA = r"(?:입니다|이에요|이다)"
_STANCE_END = rf"(?:{_ASSERT}|{_COPULA})(?![가-힣])"
_ASSESSMENT_END = rf"(?:(?:적(?:인\s*입장)?)?{_COPULA}|적으로\s*(?:평가|생각){_ASSERT})(?![가-힣])"
TOPIC_ASSESSMENT = pattern(rf"(?:긍정|부정|중립)적{_COPULA}")
STANCE_WORDS = ("찬성", "반대", "긍정", "부정", "중립")
STANCE_OBJECT = pattern(
    r"(?<!\w)([가-힣\d]+(?:\s+(?:도입|시행|폐지))?)에(?:는|도)?\s*"
    r"(?=대해|대한|대하여|관해|관하여|찬성|반대)"
)
STANCE_SUBJECT = pattern(r"(?<!\S)(?!\S*(?:에|에서|대해서|관해서|으로)는\s)(?P<noun>\S+?)(?:은|는|이|가)\s+")

# Volitional endings distinguish the writer's choice from purchase history, a
# possibility or an instruction. A repeat visit/viewing is evaluative evidence.
_WILL = r"(?:겠습니다|겠어요|겠다|려고\s*(?:합니다|해요|한다)|기로\s*(?:했습니다|했어요|했다))"
_AGAIN = r"(?:다시(?:는)?|두\s*번(?:\s*다시)?|한\s*번\s*더|또)"
_BUY = r"(?:재구매|재방문|재관람|구매|구입)(?:를|을)?\s*하|사"
_LEAVE = r"(?:매장|가게|진열대|매대|선반|상점)에(?:다|다가)?\s*(?:그대로\s*)?두고\s*오"
_REPEAT = rf"{_AGAIN}\s*(?:찾아가|찾|방문하|관람하|보|가|사|구매하)"
_INTEND = r"할\s*(?:생각|의향|의사|계획|마음)(?:(?:이|가|은|는)?\s*있(?:습니다|어요|다)|입니다|이에요)"
_ACTION_YES = rf"""(?<![가-힣])(?:(?:{_BUY}|{_REPEAT}){_WILL}
    |(?:재구매|재방문|재관람|구매|구입){_INTEND}|{_REPEAT}고\s*싶(?:습니다|어요|다))(?![가-힣])"""
_ACTION_NO = rf"""(?<![가-힣])(?:{_LEAVE}{_WILL}|(?:반품|환불)(?:을|를)?\s*하{_WILL}
    |(?:재구매|재방문|재관람|구매|구입)할\s*(?:생각|의향|의사|계획|마음)(?:이|가|은|는)?\s*없(?:습니다|어요|다)
    |(?:{_BUY}|{_REPEAT}|보|찾아가)지\s*않(?:겠습니다|겠어요|겠다|을\s*(?:겁니다|거예요))
    |(?:{_BUY}|{_REPEAT}|쓰|사용하|찾아가|보)고\s*싶지\s*않(?:습니다|아요|다)
    |(?:차라리|대신)\s*(?:다른|딴)\s*[가-힣]{{1,10}}(?:을|를)\s*(?:고르|택하|선택하){_WILL}
    |다른\s*(?:대안|선택지|제품|모델|곳)(?:을|를|으로|로)?\s*(?:알아보|찾아보|바꾸|옮기|갈아타){_WILL}
    |{_AGAIN}\s*안\s*(?:봅니다|볼래요|보겠습니다|갑니다|가겠어요|삽니다|사겠습니다))(?![가-힣])"""
ACTION_FORMS = (_ACTION_YES, _ACTION_NO)
ACTION = pattern("|".join(ACTION_FORMS))
_PURCHASE = r"(?:사|구매하|구입하|주문하)"
BUY_ADVICE = rf"(?<![가-힣]){_PURCHASE}(?:세요|십시오)$"
DECLINE_ADVICE = rf"(?<![가-힣])(?:{_PURCHASE}지(?:는)?\s*(?:마세요|마십시오|마요)|{_LEAVE}세요)$"
PURCHASE_ADVICE = pattern(f"{BUY_ADVICE}|{DECLINE_ADVICE}")
PERSONAL_FRAME = pattern(r"""(?<![가-힣])(?:저라면|나라면|(?:제|내)\s*돈이라면)(?![가-힣])
    |\bif\s+I\s+were\s+you\b
    |\bif\s+(?:(?:it|this|that)\s+(?:were|was)|I\s+(?:were|was)\s+spending)\s+my\s+(?:own\s+)?money\b""")
COMPULSION = pattern(r"(?:어쩔\s*수\s*없이|마지못해|(?:업무상\s*)?의무(?:로|여서|라서))(?:\s|$)")
ONLY_DUTY = pattern(r"^(?:(?:하지만|그렇지만|다만|그건|그것은|이는)\s+)*(?:업무상\s*)?의무일\s*뿐(?:입니다|이에요|이다)$")

# A finite, affirmative edit of the author's prior assertion. Quoted marks
# and third-party reports are masked or excluded before this is interpreted.
REVISION = pattern(r"""(?<![가-힣])(?:정정|번복)(?:합니다|할게요|하겠습니다|하자면|할게)(?![가-힣])
    |^(?:정정|correction|let\s+me\s+correct\s+that|I\s+take\s+that\s+back)(?=\s*[:：-]|$)
    |(?:추천|의견|판단|발언|말|입장|평가)(?:은|는|을|를)?\s*(?:철회|취소)(?:합니다|할게요|하겠습니다)(?![가-힣])""")

# The action under recommendation determines its direction. Keep the action
# and its governing verb in one match so outer negation applies only once.
_TAKE_KO = r"(?:보|읽|듣|사|쓰|신|먹|타|고르|택하|사용하|이용하|선택하|구매하|구입하|설치하|방문하|신청하)"
_AVOID_KO = r"(?:피하|거르|건너뛰|생략하)"
_NOMINAL_KO = r"(?:는\s*(?:것을|걸|편을|쪽을)|기(?:를)?|길)"
_ADVISE_KO = r"\s*(?:(?:꼭|적극|강력히)\s*)?(?:추천|권장|권(?:하|합|해|드))"
_REFRAIN_KO = r"지\s*말\s*(?:것을|걸|기(?:를)?|길)"
_TAKE_EN = r"(?:using|watching|reading|trying|buying|choosing|picking|getting|wearing|taking|visiting|installing|ordering)"
_AVOID_EN = r"(?:avoiding|skipping)"
_ADVISE_EN = r"\brecommend(?:ed)?\s+"
_YOU_EN = r"(?:that\s+)?you\s+"
_NOT_EN = r"(?:(?:do\s+)?not|don['’]t)"
_USE_VERB_EN = r"(?:use|watch|read|try|buy|choose|pick|get|wear|take|visit|install|order)"
ADVICE_FOR_TARGET = rf"""
    (?<![가-힣])(?:(?:{_TAKE_KO}|{_AVOID_KO}지\s*않|안\s*{_AVOID_KO}){_NOMINAL_KO}|{_AVOID_KO}{_REFRAIN_KO}){_ADVISE_KO}
    |{_ADVISE_EN}(?:{_TAKE_EN}|(?:not|against)\s+{_AVOID_EN}|{_YOU_EN}(?:{_USE_VERB_EN}|{_NOT_EN}\s+(?:avoid|skip)))\b"""
ADVICE_AGAINST_TARGET = rf"""
    (?<![가-힣])(?:(?:{_TAKE_KO}지\s*않|안\s*{_TAKE_KO}|{_AVOID_KO}){_NOMINAL_KO}
                 |{_TAKE_KO}{_REFRAIN_KO}|(?:피할|거를|건너뛸|생략할)\s*(?:것을|걸)){_ADVISE_KO}
    |{_ADVISE_EN}(?:{_AVOID_EN}(?:\s+{_TAKE_EN})?|not\s+{_TAKE_EN}|against(?:\s+{_TAKE_EN})?
                  |{_YOU_EN}(?:avoid|skip|{_NOT_EN}\s+{_USE_VERB_EN}))\b"""

# The strength distinguishes a decision about use from an individual quality.
PREDICATES = [
    (3, 1, _ACTION_YES),
    (3, -1, _ACTION_NO),
    (3, 1, BUY_ADVICE),
    (3, -1, DECLINE_ADVICE),
    (3, -1, r"(?<![가-힣])건너뛰(?:세요|십시오|는\s*(?:편이|게|것이)\s*(?:좋|낫))"),
    (3, 1, rf"(?<![가-힣])(?:찬성{_STANCE_END}|긍정{_ASSESSMENT_END})"),
    (3, -1, rf"(?<![가-힣])(?:반대{_STANCE_END}|부정{_ASSESSMENT_END})"),
    (3, 0, rf"(?<![가-힣])중립{_ASSESSMENT_END}"),
    (3, 1, ADVICE_FOR_TARGET),
    (3, -1, ADVICE_AGAINST_TARGET),
    (
        2,
        0,
        r"좋지도\s*나쁘지도\s*않|나쁘지도\s*좋지도\s*않|그저\s*그렇|그저\s*그래|무난|평범|보통(?:입|이에|이었|이다)",
    ),
    (
        3,
        -1,
        r"""추천(?:하기|하기는|하긴|드리기|드리긴)\s*(?:어렵|어려|힘들|힘듭)
        |권(?:하기|하긴|해\s*드리기)\s*(?:어렵|어려|힘들|힘듭)|비추천|부적합|부적절|비추(?!어)
        |피하(?:는\s*(?:편이|게|것이)\s*(?:좋|낫)|세요|길|십시오)|피하시|피해야
        |(?:두|놓|쓰|신|읽|타|고르|택하|이용하|사용하|구매하|선택하|사|보)지\s*(?:마세|마시|말|않는\s*(?:편이|게|것이)\s*(?:좋|낫))
        |다른\s*(?:제품|모델|선택지|대안)(?:을|를)?\s*(?:찾|고르|택하|선택하)겠|거르(?:세|는\s*(?:편|게))|맞지\s*않|어울리지\s*않|무리(?:입|예|입니다|가\s*있)|포기하
        |\b(?:(?:would|will)\s+not\s+(?:buy|choose|pick)|wouldn['’]t\s+(?:buy|choose|pick)|avoid|unsuitable|inadvisable|inappropriate|skip|against)\b|لا\s*أنصح|ไม่แนะนำ""",
    ),
    (
        3,
        1,
        r"""추천|권장|권(?:합|하|해|할|하고|했|한다|합니다|드)|적합|적절
        |어울(?:리|려|립)|잘\s*맞|알맞|제격|안성맞춤|적격|(?:고르|택하|선택하)겠|낫(?:다|습|네|다고)|더\s*나(?:아|은)|탁월한\s*선택|좋은\s*선택
        |(?:선택|구매|사용)(?:해도|하셔도)\s*(?:좋|괜찮|무방)|(?:쓸|살|사용할)\s*만
        |(?:쓰|사용하|고르|사)는\s*(?:편이|게|것이)\s*(?:좋|낫)|무리(?:가|는)?\s*없
        |(?:가치|값어치)(?:는|가|도)?\s*(?:충분|있(?:습니다|어요|다))|손(?:을)?\s*들|\b(?:(?:would|will)\s+(?:buy|choose|pick)|recommend(?:ed)?|suitable|ideal|worthwhile|excellent\s+choice)\b
        |أنصح|أوصي|เหมาะ|แนะนำ""",
    ),
    (
        2,
        -1,
        r"""걱정|지치|지쳤|속상|지긋지긋|괴롭|당황|실망|불만|불편|불안정|불안|불친절|불량|불쾌|불충분|불리|부족|아쉽|아쉬|(?<![가-힣])별로|최악
        |도움(?:이|은|도)?\s*(?:(?:영|전혀|별로)\s*)?(?:안\s*(?:되|돼)|되(?:진|지)\s*않)|형편없|마음에\s*(?:안|들지)|맘에\s*안|싫|나쁘|나빠|나쁜|나쁩|나빴|못하|못해|못합
        |후회|짜증|엉망|답답|거슬|취약|위험|해롭|불합격|실패|심각|지나치게\s*(?:높|낮)|터무니없|문제(?:가|는)?\s*(?:많|있|있습)
        |어렵|어려(?:워|웠|운|울)|힘들|힘듭|느리|느려|느린|비싸|비싼|비쌉|비쌌|무겁|무거[워운웠]
        |시끄(?:럽|러)|소음(?:이|은)?\s*(?:크|커|심)|약하|약해|떨어(?:지|져)|짧(?:아|습|다)
        |\b(?:bad|poor|terrible|awful|disappoint\w*|hate|dislike|unreliable|frustrat\w*|expensive|slow|noisy|uncomfortable|unhappy|weak|worse|broken)\b
        |\b(?:tastes?|tasted|sounds?|sounded|reads?|read)\s+(?:rather\s+|quite\s+|a\s+little\s+)?(?:bland|flat|dull|lifeless|tedious)\b|سيئ|سيء|مزعج|بطيء|أكره|แย่|ผิดหวัง|แพง|เกลียด""",
    ),
    (
        2,
        1,
        r"""선호|합격|만족|마음에\s*(?:드|들|든|듭)|맘에\s*(?:드|들)|훌륭|우수|편리|편안|쾌적|유용|효율적
        |효과적|믿을\s*만|든든|마음에\s*쏙|마음에\s*꼭|반갑|기쁘|기뻐|기쁜|즐겁|즐거|고맙|감사
        |좋(?:아|았|다|습|네|은|을|고|지|더|으|긴|게|군|았|나|냐|습니까|아요|음)|괜찮|충분|넉넉
        |친절|안정적|매력|인상적|최고|뛰어나|뛰어납|뛰어난|강점|장점|편하|편해|편합
        |조용|빠르|빨라|빠른|빠릅|저렴|가볍|가벼[워운웠]|선명|밝(?:아|고|습|다)|오래\s*(?:가|갑)
        |\b(?:good|great|excellent|love|like[d]?|happy|pleased|satisfied|useful|outstanding|reliable|quiet|bright|fast|comfortable|wonderful|perfect|better|helpful)\b
        |جيد|ممتاز|رائع|أحب|ดีมาก|ดี|ชอบ""",
    ),
]
PREDICATE = pattern("|".join(f"(?P<p{i}>{expr})" for i, (_, _, expr) in enumerate(PREDICATES)))

ASPECT = pattern(r"""배터리(?:\s*수명)?|(?:지속|상영)\s*시간|(?<![가-힣])시간|화면|디스플레이|해상도|선명도|밝기|조명|광량|눈부심|화질
    |가격|요금|비용|가성비|무게|바람|키보드|크기|음질|볼륨|소리|소음|풍량|속도|성능|응답|반응|지연|내구성|품질|디자인
    |마감|촉감|착용감|필기감|그립감|휴대성|출력|높이|초점|대비|보온|음정|배송|포장|서비스|맛|향|발열|진동|조작성|설치|사용성|안정성|무선\s*연결
    |\b(?:battery(?:\s+life)?|price|cost|weight|screen|display|brightness|light|sound|design|speed|quality|noise|service)\b
    |السعر|البطارية|ราคา|แบตเตอรี่""")
INTENT = pattern(r"""야간|심야|밤(?:중)?|낮|주간|주말|평일|출근|퇴근|통근|출퇴근|출[장근]|여행|휴대|이동
    |사무실|사무|업무|회의(?:실)?|강의(?:실)?|수업|학습|공부|독서(?:실)?|도서관|침실|안방|거실|집안|실내|실외|야외
    |운동|달리기|조깅|등산|산책|캠핑|운전|주차|게임|게이밍|방송|촬영|녹음|편집|영상\s*시청|음악\s*감상
    |수면|취침|초보(?:자)?|숙련자|전문가|아이(?:들)?|어린이|노인|노년층|[가-힣]{2,12}용(?=으로|으론|에는|에도|으로는|\s|[?!.,])
    |\b(?:outdoors?|indoors?|travell?ing|travel|office|work|study|gaming|bedroom|commuting|night|daytime)\b""")
USE_ALIASES = {
    "심야": "밤",
    "야간": "밤",
    "주간": "낮",
    "취침": "수면",
    "야외": "실외",
    "게이밍": "게임",
    "수업": "강의",
    "안방": "침실",
    "조깅": "달리기",
    "출장": "출장",
    "아이들": "어린이",
    "아이": "어린이",
    "출근": "출퇴근",
    "통근": "출퇴근",
    "퇴근": "출퇴근",
    "초보자": "초보",
    "사무실": "사무",
    "업무": "사무",
    "indoor": "실내",
    "indoors": "실내",
    "outdoor": "실외",
    "outdoors": "실외",
    "bedroom": "침실",
    "night": "밤",
    "daytime": "낮",
    "집안": "실내",
}
USE_ACTIVITY = {"강의실": "강의", "헬스장": "운동"}
# Containment is directional. Only known opposites justify rejecting a use.
USE_PARENT = dict.fromkeys(("거실", "침실", "회의실", "강의실"), "실내")
USE_OPPOSITE = {"실내": "실외", "실외": "실내", "낮": "밤", "밤": "낮", "평일": "주말", "주말": "평일"}
ATTRIBUTION = pattern(r"""(?P<reporter>(?:사람들|사용자들|이용자들|다른\s*분들|후기들?|리뷰들?|고객|친구|지인|동료|판매원|점원|직원|타인|일각|누군가
    |(?:사장|선생|교수|대표|매니저|전문가|작가|감독|상담원|강사|팀장|담당자|평론가|기자|주인)님?)
    (?:의\s*(?:의견|평가))?(?:에(?:서|서는|선)|은|는|가|이|도|들|에\s*따르면))
    |(?:판매원|점원|직원|친구|동료)의\s*(?:조언|권고|추천)|에\s*(?:따르면|의하면)|(?:다는|라는|한다는)\s*(?:광고|선전|홍보|글|평판)(?:[이가은는와과]|\s+)
    |(?:다|라|자)며\s+[가-힣]{1,12}(?:대요|답니다|다고\s*해요)
        |(?:다고|라고|다는|라는|다는\s*말도)\s*(?:들|하|합|말|평|후기|리뷰|의견|주장|이야기|얘기|사람|분|하더|했|전|적|쓰|해)
    |\b(?:(?:(?:my|our|your|their|the|a)\s+(?:friends?|family|colleagues?|coworkers?|neighbou?rs?|teammates?|tablemates?|parents?|teachers?|partners?|sellers?|salespeople|salesperson|reviewers?)|they|someone|she|he)
    \s+(?:love[ds]?|like[ds]?|hate[ds]?|prefer(?:s|red)?|(?:would|will)\s+\w+|thinks?|calls?|says?|said|told|wrote|advise[ds]?|recommend(?:s|ed)?)
    |according\s+to|reviews?\s+(?:say|claim))\b""")
DENIED_SPEECH = pattern(r"""\b(?:i|we)(?:\s+(?:never|haven['’]t|have\s+not)\s+(?:said|claimed|suggested|told)
    |\s+(?:didn['’]t|did\s+not)\s+(?:say|claim|suggest|tell)
    |(?:['’]m|['’]re|\s+am|\s+are)\s+not\s+(?:saying|claiming|suggesting))\b
    |(?:다고|라고)\s*(?:말|권유|추천|조언)(?:한\s*(?:적[이은]?|것[은이]?|건)\s*(?:없|아니)|하지\s*않았)""")
SELF = pattern(r"""저(?:는|도|라면|에게|한테)|제가|제\s*(?:생각|경험|결론|판단|소감|의견|입장|평가)|직접\s*(?:써|사용|경험)
    |개인적|내(?:가|게|\s*생각)|나는|제가\s*보기|\b(?:personally|i\s+(?:think|found|recommend|feel|prefer))\b""")
# Match an affirmative assertion. The stem for "agree" also occurs in "do not agree."
ENDORSE = pattern(r"""(?:동의|공감)(?:합니다|했습니다|한다|해요|했어요|한다는\s*입장입니다)(?![가-힣])
    |같은\s*생각(?:입니다|이에요)|\bi\s+agree\b""")
QUOTE_LINK = pattern(r"""\s*(?:이?라는|이?란|라고\s*한|다는)?\s*
    (?:(?:의견|평가|생각|주장|말)(?:에(?:는|도)?|에는|에도)?\s*)?(?:(?:저|나)(?:도|는)\s*)?""")
CONCLUSION = pattern(r"""결론|종합(?:하면|해|적으로)|전반적|전체적|총평|최종|결국|따라서|그러므로|그래서|정리(?:하면|하자면)
    |한마디로|요약(?:하면|하자면)|\b(?:overall|ultimately|in\s+conclusion|therefore|all\s+in\s+all)\b""")
BALANCE = pattern(r"""어느\s*쪽도\s*(?:우세하|낫)지\s*않|장단점|일장일단|우열(?:을|이)?\s*(?:가리기|없|정하기)|(?:용도|취향|상황|선호|조건|기준|(?<=[가-힣])(?:한지|는지))에\s*따라
    |각각(?:의)?\s*장점|어느\s*(?:한쪽|쪽)(?:이|을|도)?\s*.{0,12}(?:어렵|없)|각기\s*다른|\b(?:pros\s+and\s+cons|depends\s+on\s+your|equally\s+good)\b""")
UNKNOWN = pattern(r"""(?:어떤|어느|무슨)\s*(?:모델|제품|기기|기종|대상|용도).{0,48}?(?:인지|뜻하는지|알려|말씀|인가요)|(?:정보|자료|맥락|단서|근거|경험|사양|설명|내용|증거)(?:이|가|은|는|만으로는|만으론|만으로|으로는)?\s*(?:더\s*)?(?:부족|없|필요)
    |(?:찬성|반대)(?:하지(?:는|도)?\s*(?:않|못)|할\s*수\s*없|하기(?:는|가)?\s*(?:어렵|어려|힘들))[가-힣]*
    |(?:판단|평가|확인|단정|답변|비교|결정|말씀)(?:은|는|가|을|이|하기|하기는|할\s*수|하기엔|하긴|드리기|하기가)?\s*(?:아직\s*)?(?:어렵|어려|불가|못|없|힘)
    |(?:알|말할)\s*수\s*없|모르(?:겠|고|는|니|다|지)|모릅|미정|불분명|불확실|글쎄|애매|모호|확신(?:이|할\s*수)?\s*없
    |\b(?:not\s+sure|unsure|can['’]t\s+(?:tell|decide)|cannot\s+(?:tell|decide)|insufficient|unclear
    |(?:i|we)\s+(?:don['’]t|do\s+not)\s+know|not\s+enough\s+information
    |(?:that|it|this)\s+hinges\s+on|(?:still|remains?)\s+an\s+open\s+question
    |(?:i|we)(?:\s+have\s+not|\s+haven['’]t)\s+(?:yet\s+)?(?:decided|made\s+up\s+(?:my|our)\s+mind))\b""")

PENDING_RECOMMENDATION = pattern(r"""
    (?:추천|권장)하지\s*않는다는\s*(?:뜻|의미)(?:은|는|가)?\s*(?:아닙|아니)
    |(?:추천|권장)(?:\s*여부|할지(?:\s*(?:말지|여부))?|해도\s*(?:될지|좋을지)|한다는\s*(?:뜻|의미))
    (?:은|는|도|를|가|에\s*대해서는)?
    \s*(?:(?:아직|좀|조금|좀\s*더|더|아직은|계속|잘|쉽게)\s*){0,3}
    (?:(?:결정|정|판단)(?:하?지|하진|을|은)?\s*(?:못|않|안|보류|유보)
      |(?:마음|결론|입장|생각)(?:을|를|은|는)?\s*(?:못\s*(?:정|내리|내렸)|(?:정하|내리)지\s*못)
      |못\s*(?:정했|정하|정해|결정)
      |(?:결정|판단|정)할\s*수\s*없|(?:결정|판단)하기(?:는|가)?\s*(?:어렵|어려)
      |(?:고민|검토|논의|생각)(?:\s*중|해\s*(?:봐|보)|하|할)|보류|미정|모르|모릅|아닙|아니)
    |(?:추천|권장)(?:을|은|는)?\s*(?:아직\s*)?(?:보류|유보)(?:합니다|할게요|하겠습니다)
    |^(?:it|that|this)\s+depends\s+on\s+(?:whether|how\s+(?:much|often|long))\s+you\b
    |\b(?:I|we)(?:(?:\s+have\s+not|\s+haven['’]t)\s+(?:yet\s+)?decided(?:\s+yet)?
      |(?:['’]m|['’]re|\s+am|\s+are)\s+(?:still\s+)?(?:not\s+sure|unsure|undecided|considering|deciding|on\s+the\s+fence)(?:\s+about)?
      |\s+(?:can['’]t|cannot)\s+decide|\s+(?:don['’]t|do\s+not)\s+know)
    \s+(?:(?:whether(?:\s+or\s+not)?|if)\s+|(?=(?:I|we)(?:['’]d|\s+would)\b))
    (?:(?:I|we)(?:['’]d)?\s+)?(?:(?:to|should|would|can|could)\s+)?recommend\b
    |(?:(?:おすすめ|お勧め|推薦)(?:する|できる|してよい)|勧める)か(?:どうか)?(?:は|を)?[、,]?\s*(?:まだ)?(?:決めてい(?:ない|ません)|決めかね|検討中|未定|迷って)
    |(?:[还還][没沒](?:有)?|[还還尚]未|[还還]在考[虑慮])(?:[决決]定|想好|想清楚)?(?:是否|要不要|[该該]不[该該])(?:向.{1,8})?推[荐薦]
    |(?:是否|要不要|[该該]不[该該])推[荐薦][^。？！,，\n]{0,28}[，,]?\s*我?(?:[还還][没沒]有?|尚未)(?:拿定主意|想好|[决決]定|想清楚)
    |ยัง(?:ตัดสินใจไม่ได้|ไม่ได้ตัดสินใจ|ไม่แน่ใจ)(?:ครับ|ค่ะ)?(?:ว่า)?(?:ควร|จะ|ควรจะ)?แนะนำ
    |لم\s+(?:[أا]قرر|[أا]حسم\s+[أا]مري)\s+(?:بعد\s+)?(?:بشأن\s+)?(?:ما\s+)?[إا]ذا\s+(?:كنت\s+)?(?:س?[أا]نصح|س?[أا]وصي)
    |\bich\s+(?:habe\s+(?:mich\s+)?(?:noch\s+)?nicht\s+entschieden|bin\s+(?:mir\s+)?(?:noch\s+)?(?:nicht\s+sicher|unentschlossen|unsicher))
        \s*,?\s*ob\s+ich\b[^.!?\n]{0,36}\bempfehl(?:e|en)\b
    |\bob\s+ich\b[^.!?\n]{0,36}\bempfehl(?:e|en)(?:\s+würde)?\s*,?\s*
        (?:weiß\s+ich\s+(?:noch\s+)?nicht|habe\s+ich\s+(?:noch\s+)?nicht\s+entschieden)
""")

IRONY_MARKER = pattern(r"""
    [.!。！\s]*(?:[\[(（]\s*)?(?:/s|sarcasm|that\s+was\s+sarcasm|i(?:'m|\s+was)\s+being\s+sarcastic
    |반어(?:법)?(?:입니다|예요)|비꼬는\s*겁니다|ประชด(?:ครับ|ค่ะ)?|كنت\s+أسخر|皮肉です|这是讽刺|這是諷刺
    |das\s+war\s+ironisch|ironie)[.!。！\s\])）]*
""")

# A reviewer can explicitly postpone a final verdict after describing a sample.
RESERVATION = pattern(r"""(?:I|we)(?:['’]ll|\s+will)\s+(?:reserve\s+(?:my\s+|our\s+)?judg(?:e)?ment|
    (?:decide|make\s+up\s+(?:my|our)\s+mind)\s+(?:once|after|when)\s+(?:I|we)(?:['’]\w+|\s+)\b.*)|
    (?:i|we)\s+(?:have\s+not|haven['’]t)\s+(?:yet\s+)?(?:decided|made\s+up\s+(?:my|our)\s+mind)(?:\s+yet)?|
    (?:(?:저는|나는|전|난)\s*)?(?:아직\s*)?(?:최종\s*)?(?:판단|평가|결정)(?:을|은)?\s*
    (?:(?:미루|보류하)겠(?:습니다|어요|다)|보류합니다|하지\s*(?:않았|못했)습니다|내리기\s*어렵습니다)""")

# Measurements and concrete descriptive predicates support a neutral decision.
LITERAL_CHANGE = pattern(r"""(?:간격|길이|거리|기간|시간|침묵|휴지)(?:이|가|은|는|도)?
    \s*(?:(?:같은|일정한|동일한)\s*비율(?:로|만큼)|(?:절반|반)(?:으로|만큼)
    |[\d.]+\s*(?:분|초|시간|cm|mm|m|%)(?:로|으로|만큼|씩))\s*짧아(?:지|져|졌|집|진)
    |(?:낱(?:장|개|알|조각)(?:으로|로)|(?:한|두|세|[\d]+)\s*(?:장|개|조각|알)씩|서로)\s*떨어(?:지|져|졌|집|진)""")
GROUPING = pattern(r"""(?<![가-힣])[가-힣]{1,20}(?:별로|마다)(?:\s+[가-힣\d]+){0,3}\s+
    (?:(?:정리|분류|구분|집계|배정|배치)(?:합니다|한다|해요|하세요|하는\s*(?:방법|방식)|해\s*두)
    |(?:묶|나누)(?:습니다|어요|세요|는\s*(?:방법|방식)|어서)|나눕니다|나눠(?:요|서|\s*두))""")
PASSIVE_CONTENT = pattern(r"(?:실려|적혀|인쇄돼|등록돼|표시돼|쓰여|기재되어|표시되어|적혀져)\s*있(?:습니다|어요|다)")
FACT = pattern(r"""(?<!\d)\d+(?:[.,]\d+)?\s*(?:kg|cm|mm|mah|gb|hz|분|시간|원|개|단계|초|년|월|일|인치|g|(?:킬로|밀리)?그램)
    (?=$|[^\w]|(?:입니|이다|이에요|예요|이며|이고|부터|까지|이상|이하|정도|가량|동안|마다)|(?:으로|[의로에이가는은을를씩])(?![가-힣]))
    |(?:할|볼|바꿀|열|찾을|얻을|쓸)\s*수\s*있(?:습|어|다)|(?:에|안에|위에|옆에)\s*(?:있습니다|있어요|있다)
    |(?:종류|방식|위치|색상|형태|제도)(?:입니다|예요|이에요)|(?:와|과|서로|마다)\s*다(?:릅|른|르)
    |(?:제공|지원|탑재|장착|포함|구성|측정|출시|설계)(?:합|한|하|돼|되|했|됩)
    |""" + PASSIVE_CONTENT.pattern + r"""
    |(?:(?<!다음)(?<!위)(?<!아래)[와과]\s+같(?:습니다|아요|다))|(?:오전|오후|새벽|저녁)\s*(?:[한두세네]|다섯|여섯|일곱|여덟|아홉|열(?:한|두)?|\d+)\s*시
    |\b(?:runs?|lasts?|takes?|weighs?|measures?)\s+(?:for\s+|about\s+|roughly\s+|approximately\s+|around\s+)*
    (?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|half\s+an?)\s+
    (?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|miles?|kilomet(?:er|re)s?|kilograms?|pounds?)\b
    |\b(?:leaves?|departs?|arrives?|starts?|begins?|opens?|closes?)\b(?:\s+[\w'-]+){0,6}\s+at\s+
    (?:\d{1,2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|(?:half|quarter)\s+(?:past|to)\s+\w+|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight))\b
    |(?:이?라는\s*뜻|단위로\s*나타냅|(?:을|를)\s*(?:뜻합|의미합))
    |\b(?:contains?|weighs?|includes?|measures?|is\s+(?:made|located|defined\s+as)|stands\s+for
        |(?:was|were)\s+(?:released|launched|introduced))\b""" + "|" + LITERAL_CHANGE.pattern)
PROCEDURE = pattern(r"""(?:누르|눌러|선택|확인|설정|연결|입력|교체|열|닫|끄|켜|실행|참고|기다리|분리|끼우|넣|설치)
    (?:하|해\s*주|으|어\s*주)?(?:세요|십시오|시면|면\s*됩|합니다|한다|고\s)
    |(?:보여\s*주|제시하|기입하|작성하|기재하|적|제출하)(?:고\s|면|으면|세요|십시오|시면)
    |(?:^|(?<=,\s))(?:(?:first|then|next|finally|please)\s+)?(?:scan|pull|push|fill\s+(?:in|out)|sign|submit|tap|enter|attach|upload)\s+(?:the|a|your|this|that)\b
    |^(?:tap|select|press)\s+[\w-]+(?:\s+[\w-]+){0,3}\s+on\s+(?:the|your)\s+(?:screen|display|keypad)\b
    |\b(?:press|open|turn\s+(?:off|on)|select|click|connect|install|insert)\b|ขั้นตอน|กด|اضغط""" + "|" + GROUPING.pattern)
CONDITION = pattern(r"""(?:다면|라면|으면|일\s*때|할\s*때|경우에만|한해서|에서만|[가-힣]면)(?=\s|$|[,，])
    |\b(?:if|unless|provided\s+that|only\s+when)\b""")
NOMINAL_RECOMMENDATION = pattern(r"""(?:추천|권장)\s*(?:기능|시스템|알고리즘|목록|기준|횟수|용량|여부)
    |\brecommended\s+(?:dose|list)\b""")

EXCLUSIVE = pattern(
    r"""때에?만|경우에만|에서만|에만|(?:으)?로만|에게만|한해(?:서)?|한합|한정|\bonly\s+(?:if|for|when)\b"""
)
POST_CONDITION = pattern(
    r"""^(?:단(?=[,，\s]|$)|다만|단서|조건은|provided\s+that\b|only\s+(?:if|when|for)\b)"""
)
LIMITING_END = pattern(
    r"""(?:(?:경우|조건|사용|때)(?:에?만(?:요|입니다)?|에\s*한(?:합니다|해요|정됩니다))|(?:이어야|여야)\s*(?:합니다|해요))$"""
)
COURTESY = pattern(r"""(?:감사(?:드립니다|드려요?|합니다|해요?)|고맙(?:습니다|네요)|고마워요?)(?![가-힣])""")
