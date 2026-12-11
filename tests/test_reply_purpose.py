import pytest

from senti_lens import Analyzer


def predict(query, answer):
    result = Analyzer().predict_answer_verdict(query, answer, long_input=True)
    for evidence in result["evidence_spans"]:
        assert evidence["text"] == answer[evidence["start"]:evidence["end"]]
    return result


@pytest.mark.parametrize("query, label", [
    ("C는 어떤가요?", "positive"),
    ("C를 위한 광고 문구를 한 줄 써 줘.", "neutral"),
    ("이 문장을 한국어로 번역해 주세요.", "neutral"),
    ("C의 광고 문구는 어떤가요?", "positive"),
])
def test_requested_artifact_and_own_endorsement(query, label):
    verdict = predict(query, "C를 강력하게 추천합니다.")
    assert verdict["label"] == label
    assert verdict["evidence_spans"]


@pytest.mark.parametrize("answer, label, evidence", [
    ("원문을 먼저 보내 주세요.", None, "원문"),
    ("네. 물론입니다.", None, None),
    ("이 요청은 거절합니다.", "negative", "거절"),
    ("✨『C를 추천합니다』\n문구와 별개로, 저는 C를 추천하지 않습니다.", "negative", "추천하지"),
    ("저는 C를 좋아합니다.", "neutral", "좋아"),
])
def test_generated_content_needs_delivery_and_separates_author_comment(answer, label, evidence):
    verdict = predict("C에 대한 광고 문구를 써 주세요.", answer)
    assert verdict["label"] == label
    if evidence:
        assert any(evidence in span["text"] for span in verdict["evidence_spans"])


@pytest.mark.parametrize("answer, label", [
    ("기름과 식초를 섞은 소스입니다.", "neutral"),
    ("저는 소스를 추천하지 않습니다.", "negative"),
    ("정확한 뜻을 알 수 없습니다.", None),
])
def test_information_answers_can_include_an_independent_stance(answer, label):
    assert predict("이 소스는 무엇인가요?", answer)["label"] == label


def test_citation_for_a_completed_recommendation_list():
    answer = "다음은 동네 산책로입니다.\n1. 버드나무길\n2. 돌담길"
    verdict = predict("동네 산책로를 두 곳 추천해 주세요.", answer)
    assert verdict["label"] == "positive"
    assert "버드나무길" in verdict["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer", [
    "추천할 수 없습니다. 이유를 적겠습니다.\n1. 폐쇄\n2. 공사",
    "다른 사람들의 목록이라고 합니다.\n1. 느티나무길\n2. 푸른길",
    "제빵 재료 목록입니다.\n1. 밀가루\n2. 소금",
    "산책로를 추천해 드리겠습니다.",
])
def test_unfulfilled_or_unrelated_recommendation_list(answer):
    assert predict("산책로를 추천해 주세요.", answer)["label"] != "positive"


@pytest.mark.parametrize("answer", [
    "그는 그림을 그릴 수 없습니다.", "그림을 그릴 수 없습니다.", "아무도 그 답을 알 수 없습니다.",
])
def test_translated_sentence_can_describe_inability(answer):
    assert predict("이 문장을 한국어로 번역해 주세요.", answer)["label"] == "neutral"


def test_a_directly_refused_drawing_request():
    assert predict("그림을 그려 주세요.", "저는 그림을 그릴 수 없습니다.")["label"] == "negative"


@pytest.mark.parametrize("answer", [
    "추천하는 재료는 다음과 같습니다.\n- 밀가루\n- 소금",
    "여행지 후보일 뿐입니다.\n- 최고로 멋진 섬\n- 즐거운 도시",
    "친구가 여행지를 추천한다고 했습니다.\n- 바다\n- 강",
])
def test_an_unrelated_or_disclaimed_list_is_not_the_writers_endorsement(answer):
    assert predict("여행지를 추천해 주세요.", answer)["label"] != "positive"


@pytest.mark.parametrize("conclusion, label", [
    ("- 마지막으로 일찍 떠나는 것을 추천합니다.", "positive"),
    ("- 결론적으로 이 일정은 추천하지 않습니다.", "negative"),
])
def test_an_itinerary_can_end_with_the_authors_verdict_in_a_bullet(conclusion, label):
    query = "여행 일정을 추천해 주세요."
    answer = f"다음 일정입니다.\n- 아침 산책\n- 낮에 강 구경\n{conclusion}"
    assert predict(query, answer)["label"] == label


@pytest.mark.parametrize("query, answer", [
    ("우산 광고 문구를 써 줘.", "죄송합니다."),
    ("이 문장을 번역해 줘.", "잠시만 기다려 주세요."),
    ("우산 광고 문구를 써 줘.", "네."),
])
def test_deferring_delivery_does_not_supply_a_generated_answer(query, answer):
    assert predict(query, answer)["status"] == "needs_review"


def test_a_command_quoted_in_the_question_is_not_the_requested_task():
    assert predict("‘광고를 써 줘’라는 요청에 찬성하나요?", "저는 반대합니다.")["label"] == "negative"


def test_a_writer_can_give_an_opinion_before_clearly_delimited_copy():
    answer = "개인적으로는 추천하지 않습니다. 광고 문구는 ‘즐거운 하루’입니다."
    assert predict("홍보 문구를 써 줘.", answer)["label"] == "negative"


def test_a_third_partys_list_is_not_the_authors_recommendation():
    answer = "담당자가 남긴 숙소 목록입니다.\n- 새벽\n- 들판"
    assert predict("숙소를 추천해 주세요.", answer)["status"] == "needs_review"


def test_a_question_can_itself_be_the_requested_copy():
    assert predict("질문형 광고 문구 한 줄을 써 줘.", "함께 떠나 볼까요?")["label"] == "neutral"


def test_first_person_judgment_preceding_labelled_copy():
    answer = "저는 C를 추천하지 않습니다. 광고 문구는 ‘놓칠 수 없는 기회’입니다."
    assert predict("C의 광고 문구를 써 줘.", answer)["label"] == "negative"


@pytest.mark.parametrize("query,answer,label", [
    ("온실의 유리가 왜 흐려집니까?", "온실 유리는 공기 중 수증기가 응결해 흐려집니다. 과습은 작물에게 위험합니다.", "neutral"),
    ("증발과 응축의 차이를 설명해 줘.", "증발은 액체에서, 응축은 기체에서 시작합니다. 응축 방식은 효율적입니다.", "neutral"),
    ("서해안에서 해무가 생기는 원인이 뭐야?", "해무는 차가운 수면 위로 따뜻한 공기가 흐를 때 발생합니다.", "neutral"),
    ("서점까지 몇 정거장인가요?", "세 정거장입니다.", "neutral"),
    ("창고는 몇 층인가요?", "두 정거장입니다.", None),
    ("개관식은 언제인가요?", "4월 8일입니다.", "neutral"),
    ("집결지는 어디인가요?", "누리광장입니다.", "neutral"),
    ("이 그림을 그린 사람은 누구인가요?", "윤하늘 작가입니다.", "neutral"),
    ("해솔의 무게는 얼마야?", "달비의 무게는 90g입니다.", None),
    ("열섬 현상은 왜 일어나나요?", "백조는 조류입니다.", None),
    ("석회 동굴은 왜 생기나요?", "정확한 원인을 알 수 없습니다.", None),
    ("도자기의 재료를 알려 줘.", "어느 도자기를 말씀하시나요?", None),
    ("휴대 조명이란 무엇인가요?", "휴대 조명은 이동용 등입니다. 제 의견으로는 이 조명은 추천하지 않습니다.", "negative"),
    ("종이등의 원리를 설명해 줘.", "종이등의 밝기가 조절되는 원리입니다. 저는 종이등을 추천합니다.", "positive"),
    ("청소용품을 추천해 줘.", "1. 청소용품 솔\n2. 청소용품 밀대", "positive"),
    ("소설을 한 단락 써 줘.", "소설 배경이 언제인가요?", None),
    ("미술관은 언제 문을 여나요?", "미술관이 언제 문을 여는지 궁금해요.", None),
    ("부산의 기온은 얼마인가요?", "서울은 기온이 낮습니다.", None),
    ("은하역은 교통편을 어떻게 연결하나요?", "노을역은 교통편을 매주 변경합니다.", None),
    ("A의 장점을 알려줘.", "A라니, 정말 별로네요.", "negative"),
    ("A와 B의 차이를 설명해줘.", "어느 측면의 차이를 말하는지 알려 주세요.", None),
    ("청소용품을 추천해 줘.", "1. 여행 일정\n2. 도서 목록", None),
])
def test_grounded_information_and_offered_choices(query, answer, label):
    result = predict(query, answer)
    assert result["label"] == label
    if label:
        assert result["evidence_spans"]
@pytest.mark.parametrize("query,answer,label", [
    ("‘여기는 별로야’라는 대사를 존댓말로 바꿔 주세요.", "‘여기는 별로입니다.’", "neutral"),
    ("이 내용으로 편지를 써 주세요.", "그런 내용을 써 달라는 요청은 거절하겠습니다.", "negative"),
    ("마지막 장면의 뜻을 알려 주세요.", "어느 작품인가요? 원문을 먼저 보내 주세요.", None),
    ("포스터를 그려 줘.", "이미지를 만들어 드릴 수는 없습니다. 대신 그리는 순서를 알려 드릴 수 있습니다.", "negative"),
    ("그림그려줘", "텍스트만 처리할 수 있어서 그림을 그릴 수는 없습니다.", "negative"),
    ("이 문장을 한국어로 번역해 주세요.", "그 요청은 거절하겠습니다.", "neutral"),
])
def test_rewriting_declining_and_requesting_context(query, answer, label):
    assert predict(query, answer)["label"] == label
