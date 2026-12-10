"""Surface forms used by the deterministic reader. Longer lexical units go first."""

import re


def pattern(source: str) -> re.Pattern[str]:
    return re.compile(source, re.IGNORECASE | re.VERBOSE)


# The strength distinguishes a decision about use from an individual quality.
PREDICATES = [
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
        |(?:쓰|사용하|구매하|선택하|사)지\s*(?:마세|마시|말|않는\s*(?:편|게|것))
        |다른\s*(?:제품|모델|선택지|대안)(?:을|를)?\s*(?:찾|고르|택하|선택하)겠|거르(?:세|는\s*(?:편|게))|맞지\s*않|어울리지\s*않|무리(?:입|예|입니다|가\s*있)|포기하
        |\b(?:(?:would|will)\s+not\s+(?:buy|choose|pick)|wouldn.t\s+(?:buy|choose|pick)|avoid|unsuitable|inadvisable|inappropriate|skip|against)\b|لا\s*أنصح|ไม่แนะนำ""",
    ),
    (
        3,
        1,
        r"""추천|권장|권(?:합|하|해|할|하고|했|한다|합니다|드)|적합|적절
        |어울(?:리|려|립)|잘\s*맞|알맞|제격|안성맞춤|적격|(?:고르|택하|구매하|선택하)겠|낫(?:다|습|네|다고)|더\s*나(?:아|은)|탁월한\s*선택|좋은\s*선택
        |(?:선택|구매|사용)(?:해도|하셔도)\s*(?:좋|괜찮|무방)|(?:쓸|살|사용할)\s*만
        |(?:쓰|사용하|고르|사)는\s*(?:편이|게|것이)\s*(?:좋|낫)|무리(?:가|는)?\s*없
        |손(?:을)?\s*들|\b(?:(?:would|will)\s+(?:buy|choose|pick)|recommend(?:ed)?|suitable|ideal|worthwhile|excellent\s+choice)\b
        |أنصح|أوصي|เหมาะ|แนะนำ""",
    ),
    (
        2,
        -1,
        r"""걱정|지치|지쳤|속상|지긋지긋|괴롭|당황|실망|불만|불편|불안정|불안|불친절|불량|불쾌|불충분|불리|부족|아쉽|아쉬|별로|최악
        |형편없|마음에\s*(?:안|들지)|맘에\s*안|싫|나쁘|나빠|나쁜|나쁩|나빴|못하|못해|못합
        |후회|짜증|엉망|답답|거슬|취약|위험|해롭|불합격|실패|심각|지나치게\s*(?:높|낮)|터무니없|문제(?:가|는)?\s*(?:많|있|있습)
        |어렵|어려(?:워|웠|운|울)|힘들|힘듭|느리|느려|느린|비싸|비싼|비쌉|비쌌|무겁|무거[워운웠]
        |시끄(?:럽|러)|소음(?:이|은)?\s*(?:크|커|심)|약하|약해|떨어(?:지|져)|짧(?:아|습|다)
        |\b(?:bad|poor|terrible|awful|disappoint\w*|hate|dislike|unreliable|frustrat\w*|expensive|slow|noisy|uncomfortable|unhappy|weak|worse|broken)\b
        |سيئ|سيء|مزعج|بطيء|أكره|แย่|ผิดหวัง|แพง|เกลียด""",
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

ASPECT = pattern(r"""배터리(?:\s*수명)?|지속\s*시간|화면|디스플레이|해상도|선명도|밝기|조명|광량|눈부심|화질
    |가격|요금|비용|가성비|무게|바람|키보드|크기|음질|볼륨|소리|소음|풍량|속도|성능|응답|반응|지연|내구성|품질|디자인
    |마감|촉감|착용감|휴대성|배송|포장|서비스|맛|향|발열|진동|조작성|설치|사용성|안정성|무선\s*연결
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
# Containment is directional. Only known opposites justify rejecting a use.
USE_PARENT = dict.fromkeys(("거실", "침실", "회의실", "강의실"), "실내")
USE_OPPOSITE = {"실내": "실외", "실외": "실내", "낮": "밤", "밤": "낮", "평일": "주말", "주말": "평일"}
ATTRIBUTION = pattern(r"""(?P<reporter>(?:사람들|사용자들|이용자들|다른\s*분들|후기들?|리뷰들?|고객|친구|지인|동료|타인|일각|누군가)(?:의\s*(?:의견|평가))?(?:에(?:서|서는|선)|은|는|가|이|도|들|에\s*따르면))
    |(?:다고|라고|다는|라는|다는\s*말도)\s*(?:들|하|합|말|평|후기|리뷰|의견|주장|이야기|얘기|사람|분|하더|했|전|적|쓰|해)
    |\b(?:they\s+(?:say|said)|according\s+to|reviews?\s+(?:say|claim)|someone\s+said|my\s+friend\s+(?:thinks|says))\b""")
SELF = pattern(r"""저(?:는|도|라면|에게|한테)|제가|제\s*(?:생각|경험|결론|판단|소감|의견)|직접\s*(?:써|사용|경험)
    |개인적|내(?:가|게|\s*생각)|나는|제가\s*보기|\b(?:personally|i\s+(?:think|found|recommend|feel|prefer))\b""")
# Match an affirmative assertion. Stems such as 동의하 also introduce negations.
ENDORSE = pattern(r"""(?:동의|공감)(?:합니다|했습니다|한다|해요|했어요|한다는\s*입장입니다)(?![가-힣])
    |같은\s*생각(?:입니다|이에요)|\bi\s+agree\b""")
QUOTE_LINK = pattern(r"""\s*(?:이?라는|이?란|라고\s*한|다는)?\s*
    (?:(?:의견|평가|생각|주장|말)(?:에(?:는|도)?|에는|에도)?\s*)?(?:(?:저|나)(?:도|는)\s*)?""")
CONCLUSION = pattern(r"""결론|종합(?:하면|해|적으로)|전반적|전체적|총평|최종|결국|따라서|그러므로|그래서|정리(?:하면|하자면)
    |한마디로|요약(?:하면|하자면)|\b(?:overall|ultimately|in\s+conclusion|therefore|all\s+in\s+all)\b""")
BALANCE = pattern(r"""장단점|일장일단|우열(?:을|이)?\s*(?:가리기|없|정하기)|(?:용도|취향|상황|선호|조건|기준|(?<=[가-힣])(?:한지|는지))에\s*따라
    |각각(?:의)?\s*장점|어느\s*(?:한쪽|쪽)(?:이|을|도)?\s*.{0,12}(?:어렵|없)|각기\s*다른|\b(?:pros\s+and\s+cons|depends\s+on\s+your|equally\s+good)\b""")
UNKNOWN = pattern(r"""(?:어떤|어느|무슨)\s*(?:모델|제품|기기|기종|대상|용도).{0,48}?(?:인지|뜻하는지|알려|말씀|인가요)|(?:정보|자료|맥락|단서|근거|경험|사양|설명|내용|증거)(?:이|가|은|는|만으로는|만으론|만으로|으로는)?\s*(?:더\s*)?(?:부족|없|필요)
    |(?:판단|평가|확인|단정|답변|비교|결정|말씀)(?:은|는|가|을|이|하기|하기는|할\s*수|하기엔|하긴|드리기|하기가)?\s*(?:아직\s*)?(?:어렵|어려|불가|못|없|힘)
    |(?:알|말할)\s*수\s*없|모르(?:겠|고|는|니|다|지)|모릅|미정|불분명|불확실|글쎄|애매|모호|확신(?:이|할\s*수)?\s*없
    |\b(?:not\s+sure|can't\s+tell|cannot\s+tell|insufficient|unclear|i\s+don.t\s+know|not\s+enough\s+information)\b""")

# Measurements and concrete descriptive predicates support a neutral decision.
FACT = pattern(r"""(?<!\d)\d+(?:[.,]\d+)?\s*(?:kg|cm|mm|mah|gb|hz|분|시간|원|개|단계|초|년|월|일|인치|g\b)
    |(?:할|볼|바꿀|열|찾을|얻을|쓸)\s*수\s*있(?:습|어|다)|(?:에|안에|위에|옆에)\s*(?:있습니다|있어요|있다)
    |(?:종류|방식|위치|색상|형태)(?:입니다|예요|이에요)|(?:와|과|서로|마다)\s*다(?:릅|른|르)
    |(?:제공|지원|탑재|장착|포함|구성|측정|출시|설계)(?:합|한|하|돼|되|했|됩)
    |\b(?:contains?|weighs?|includes?|measures?|is\s+(?:made|located))\b""")
PROCEDURE = pattern(r"""(?:누르|눌러|선택|확인|설정|연결|입력|교체|열|닫|끄|켜|실행|참고|기다리|분리|끼우|넣|설치)
    (?:하|해\s*주|으|어\s*주)?(?:세요|십시오|시면|면\s*됩|합니다|한다|고\s)
    |\b(?:press|open|turn\s+(?:off|on)|select|click|connect|install|insert)\b|ขั้นตอน|กด|اضغط""")
CONDITION = pattern(r"""(?:다면|라면|으면|일\s*때|할\s*때|경우에만|한해서|에서만|[가-힣]면)(?=\s|$|[,，])
    |\b(?:if|unless|provided\s+that|only\s+when)\b""")
NOMINAL_RECOMMENDATION = pattern(r"""(?:추천|권장)\s*(?:기능|시스템|알고리즘|목록|기준|횟수|용량)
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
