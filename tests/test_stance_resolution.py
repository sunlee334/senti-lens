from unicodedata import normalize

import pytest

from senti_lens import Analyzer


def verdict(query, answer):
    result = Analyzer().predict_answer_verdict(query, answer, long_input=True)
    for span in result["evidence_spans"]:
        assert 0 <= span["start"] < span["end"] <= len(answer)
        assert answer[span["start"]:span["end"]] == span["text"]
    return result


@pytest.mark.parametrize("other", ["별담", "NX-2", "ＮＸ－２"])
def test_measurement_belongs_to_the_last_named_product(other):
    answer = f"{other}의 무게는 380g입니다. 높이는 12cm입니다."
    assert verdict("해솔은 어떤가요?", answer)["label"] is None
    assert verdict(f"{other}는 어떤가요?", answer)["label"] == "neutral"


@pytest.mark.parametrize("answer,expected", [
    ("솔빛을 추천합니다. 정정합니다. 솔빛을 권하지 않습니다.", "negative"),
    ("솔빛은 별로예요. 정정합니다. 솔빛을 추천합니다.", "positive"),
    ("솔빛을 추천합니다. 추천을 철회합니다.", None),
    ("솔빛을 추천합니다. 정정합니다.", None),
    ("솔빛을 추천합니다. 친구는 ‘정정합니다. 비추천합니다.’라고 합니다.", "positive"),
    ("솔빛을 추천합니다. 정정하지 않겠습니다.", "positive"),
    ("솔빛을 추천합니다. 편집자가 예전 말을 정정합니다.", "positive"),
    ("솔빛을 추천합니다. 달비를 추천합니다. 정정합니다. 달비를 권하지 않습니다.", "positive"),
    ("솔빛을 추천합니다. 솔빛은 추천하지 않습니다.", "neutral"),
])
def test_revision_only_supersedes_the_authors_applicable_prior_assertion(answer, expected):
    result = verdict("솔빛은 어때요?", answer)
    assert result["label"] == expected
    if expected == "negative":
        assert "권하지 않습니다" in result["evidence_spans"][0]["text"]


def test_revising_a_use_keeps_the_assessment_of_other_uses():
    answer = "M은 실내에서 추천합니다. M은 실외에서 비추천합니다. 정정합니다. M은 실내에서는 비추천합니다."
    for use in ("실내", "실외"):
        result = verdict(f"M은 {use}용으로 어떤가요?", answer)
        assert result["label"] == "negative"
        assert use in result["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer,expected", [
    ("제 돈 주고 한 번 더 보겠습니다.", "positive"),
    ("두 번 다시 제 돈 주고 보지 않겠습니다.", "negative"),
    ("제 돈 주고는 두 번 안 봅니다.", "negative"),
    ("저라면 재구매하겠습니다.", "positive"),
    ("꼭 다시 찾아가고 싶습니다.", "positive"),
    ("저는 재방문할 의향이 없습니다.", "negative"),
    ("제 돈으로 솔빛을 사겠습니다.", "positive"),
    ("택배로 반품하겠습니다.", "negative"),
    ("친구가 재방문하겠다고 했습니다.", None),
    ("포장에 ‘재구매하겠습니다’라고 적혀 있습니다.", None),
    ("반품하지 않겠습니다.", None),
    ("할인하면, 재구매하겠습니다.", None),
    ("할인하면 재구매하겠습니다.", None),
    ("지난달 재구매했습니다.", None),
    ("달비를 두 번 다시 제 돈 주고 보지 않겠습니다.", None),
])
def test_volitional_choice_has_a_speaker_target_and_asserted_direction(answer, expected):
    result = verdict("솔빛은 어때요?", answer)
    assert result["label"] == expected
    if expected:
        assert result["reason"] == "behavioral_intent"


def test_edit_after_decomposed_hangul_is_grounded_in_original_answer():
    answer = normalize("NFD", "🌾 달비는 추천합니다. 정정합니다. 달비를 반품하겠습니다.")
    result = verdict(normalize("NFD", "달비는 어때요?"), answer)
    assert result["label"] == "negative"
    assert normalize("NFD", "달비를 반품하겠습니다") in result["evidence_spans"][0]["text"]


def test_explicit_korean_target_of_withdrawal_can_differ_from_the_previous_subject():
    answer = "해솔을 추천합니다. 달비를 비추천합니다. 해솔에 대한 추천을 철회합니다."
    assert verdict("달비는 어때요?", answer)["label"] == "negative"
    assert verdict("해솔은 어때요?", answer)["label"] is None


def test_describing_a_component_does_not_change_the_subject_of_a_later_choice():
    answer = "이음 단자는 뒤쪽 가운데에 있습니다. 다시 한 번 더 구매하겠습니다."
    assert verdict("솔빛은 어때요?", answer)["label"] == "positive"


@pytest.mark.parametrize("answer,expected", [
    ("업무상 의무로 다시 보겠습니다.", None),
    ("저는 다시 보겠습니다. 하지만 업무상 의무일 뿐입니다.", None),
    ("저는 다시 보겠습니다. 의무가 아닙니다.", "positive"),
    ("마지못해 다시 보겠습니다. 저는 이 영화를 추천하지 않습니다.", "negative"),
])
def test_compulsory_viewing_does_not_establish_an_authored_preference(answer, expected):
    assert verdict("이 영화는 어때요?", answer)["label"] == expected


@pytest.mark.parametrize("answer,expected", [
    ("이 제품은 다음에도 구입하려고 합니다.", "positive"),
    ("다시는 보고 싶지 않아요.", "negative"),
    ("제 선택은 분명합니다. 다른 곳을 알아보겠습니다.", "negative"),
    ("다음에도 구입할 의사가 없습니다.", "negative"),
    ("지인은 '다시는 보고 싶지 않아요'라고 했습니다.", None),
    ("지난번에 구입했다고 적혀 있습니다.", None),
    ("솔빛은 반품할 생각이 있는지 모르겠습니다.", None),
])
def test_reported_or_undecided_actions_are_not_commitments(answer, expected):
    assert verdict("솔빛은 어때요?", answer)["label"] == expected


@pytest.mark.parametrize("query,answer,expected", [
    ("솔빛을 초보 조립 실습에 써도 될까요?", "조립용으로 권합니다.", "positive"),
    ("솔빛을 초보 조립 실습에 써도 될까요?", "조립용으로는 권하지 않습니다.", "negative"),
    ("솔빛을 초보 조립 실습에 써도 될까요?", "사냥용으로만 권합니다.", None),
    ("솔빛을 운동할 때 쓸까요?", "헬스장에서만 추천합니다.", None),
    ("솔빛은 어떤가요?", "솔빛을 택하지 않는 것이 좋습니다.", "negative"),
    ("솔빛은 어떤가요?", "솔빛을 두지 않는 것이 좋지 않습니다.", "positive"),
])
def test_scoped_purpose_and_prescriptive_negation(query, answer, expected):
    assert verdict(query, answer)["label"] == expected


def test_reported_advertising_yields_to_author_after_the_contrast():
    answer = "솔빛이 좋다는 광고와 달리 직접 보니 시끄럽습니다. 저는 권하지 않습니다."
    v = verdict("솔빛은 어때요?", answer)
    assert v["label"] == "negative"
    assert "권하지 않습니다" in v["evidence_spans"][0]["text"]
    assert verdict("솔빛은 어때요?", "추천한다는 글이 많습니다.")["label"] is None


def test_quote_before_korean_particle_preserves_later_first_person_conclusion():
    answer = "매장에 적힌 '꼭 사세요'라는 문구를 보았습니다. 저는 솔빛을 권하지 않습니다."
    v = verdict("솔빛은 어때요?", answer)
    assert v["label"] == "negative"
    span, = v["evidence_spans"]
    assert span["text"] == answer[span["start"]:span["end"]] == "저는 솔빛을 권하지 않습니다"
    assert verdict("A는 어때요?", "'I don't recommend A'라는 후기뿐입니다.")["label"] is None


@pytest.mark.parametrize("answer,expected", [
    ("조명이라면 종이등을 선택할 계획입니다. 저는 종이등을 추천합니다.", "positive"),
    ("종이등의 밝기가 조절되는 원리입니다. 저는 종이등을 추천합니다.", "positive"),
    ("저는 다른 등인 솔빛을 추천합니다.", None),
])
def test_generic_explanatory_head_keeps_its_owner(answer, expected):
    assert verdict("종이등의 원리를 설명해 줘.", answer)["label"] == expected


def test_preference_for_a_replacement_does_not_transfer_to_the_rejected_target():
    assert verdict("이 서점은 어때요?", "차라리 다른 가게를 고르겠습니다.")["label"] == "negative"
    assert verdict("이 서점은 어때요?", "이 서점을 재방문할 생각입니다.")["label"] == "positive"


@pytest.mark.parametrize("query,answer,expected", [
    ("은빛 실을 사용할까요?", "은빛 실을 사용하세요.", "positive"),
    ("은빛 실을 사용할까요?", "은빛 실을 사용하지 마세요.", "negative"),
    ("큰 상자를 선택할까요?", "큰 상자를 선택하세요.", "positive"),
    ("작은 상자를 선택할까요?", "큰 상자를 선택하세요.", None),
    ("빨간 공과 파란 공 중 빨간 공을 선택할까요?", "파란 공을 선택하세요.", None),
    ("흰달 방을 이용할까요?", "먹구름 방을 예약하세요.", None),
    ("흰달 방을 이용할까요?", "먹구름 방은 권하고 싶지 않습니다.", None),
    ("흰달 방을 이용할까요?", "흰달 방은 권하고 싶지 않습니다.", "negative"),
    ("수첩을 챙길까요?", "저는 이번에는 수첩을 빼겠습니다.", "negative"),
    ("옷을 새봄집에 맡기는 거 어때?", "저라면 거기에 맡기겠습니다.", "positive"),
    ("은빛 실을 사용할까요?", "은빛 실을 사용하세요. 정정합니다. 은빛 실을 빼세요.", "negative"),
    ("은빛 실을 사용할까요?", "은빛 실을 사용하세요. 추천을 철회합니다.", None),
    ("파란 공을 선택할까요?", "상사의 지시는 다음과 같습니다. 파란 공을 선택하세요.", None),
    ("이 상자를 선택할까요?", "이 상자를 선택하세요. 하지만 저는 이 상자에 반대합니다.", "negative"),
    ("붙박이 책상을 선택할까요?", "접이식 책상을 선택하세요. 붙박이 책상을 추천합니다.", "positive"),
    ("파란 공을 선택할까요?", "포장에 ‘파란 공을 선택하세요’라고 적혀 있습니다.", None),
    ("서랍을 사용할까요?", "저는 업무상 의무로 서랍을 사용하겠습니다.", None),
    ("은빛 실을 사용할까요?", "예산이 충분하면, 은빛 실을 사용하세요.", None),
    ("회의가 오전이면 푸른 상자를 선택할까요?", "회의가 오후이면 푸른 상자를 선택하세요.", None),
    ("매장이 열려 있을 때는 파란 공을 선택할까요?", "매장이 닫혀 있을 때는 파란 공을 선택하세요.", None),
    ("작은 상자를 선택할까요?", "포장재를 사용하려면, 작은 상자를 선택하세요.", None),
    ("이 장비를 어떻게 설치하나요?", "이 장비를 선반에 두세요.", "neutral"),
])
def test_choices_require_the_authors_advice_for_this_option_and_circumstance(query, answer, expected):
    assert verdict(query, answer)["label"] == expected
