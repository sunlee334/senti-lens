import json
from pathlib import Path

import pytest

from senti_lens import Analyzer, load_jsonl


@pytest.mark.parametrize("annotation, message", [
    ({"status": "needs_review", "label": "neutral"}, "label must be null"),
    ({"status": "unavailable", "label": None}, "unavailable exactly"),
    ({"status": "classified", "label": "mixed"}, "answer_verdict.label"),
    ({"status": "classified", "label": "neutral", "evidence_spans": [
        {"source": "query", "start": 0, "end": 1},
    ]}, "evidence_spans.source"),
    ({"status": "classified", "label": "neutral", "evidence_spans": [
        {"source": "answer", "start": 0, "end": 99},
    ]}, "evidence_spans must satisfy"),
])
def test_invalid_jsonl_verdict_annotation(tmp_path, annotation, message):
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({
        "query": "질문", "answer": "답변", "query_language": "ko", "answer_language": "ko",
        "group_id": "review", "answer_verdict": annotation,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_jsonl(data)


def test_bundled_korean_regression_cases_use_disjoint_groups():
    directory = Path(__file__).resolve().parents[1] / "examples"
    training = load_jsonl(directory / "verdict-train.jsonl")
    heldout = load_jsonl(directory / "verdict-test.jsonl")
    assert {row.group_id for row in training}.isdisjoint(row.group_id for row in heldout)
    contrast = [row for row in heldout if row.group_id == "test-living-room"]
    assert len({row.answer for row in contrast}) == 3
    assert [row.answer_verdict.label for row in contrast] == ["negative", "positive"] * 3
    long = [row for row in heldout if row.group_id == "test-long-pump"]
    assert [row.observation_id for row in long] == [
        f"{position}-{label}" for position in ("start", "middle", "end") for label in ("positive", "negative")
    ]
    assert all(len(row.query + row.answer) > 192 for row in long)


@pytest.mark.parametrize("target,expected", [("다온카드", "negative"), ("소담카드", "positive")])
@pytest.mark.parametrize("clause_break", [". 대신 ", "지만 "])
def test_named_korean_targets_in_opposing_conclusions(target, expected, clause_break):
    if clause_break == "지만 ":
        answer = "다온카드는 생활비용으로 권하지 않지만 소담카드는 생활비용으로 추천합니다."
    else:
        answer = "다온카드는 생활비용으로 권하지 않습니다. 대신 소담카드를 생활비용으로 추천합니다."
    result = Analyzer().predict_answer_verdict(f"{target}를 생활비용으로 쓰는 건 어떤가요?", answer)
    assert result["label"] == expected
    assert any(target in span["text"] for span in result["evidence_spans"])
    assert all(answer[s["start"]:s["end"]] == s["text"] for s in result["evidence_spans"])


@pytest.mark.parametrize("name_a,name_b,query_a,query_b", [
    ("C", "D", "c", "Ｄ"), ("ａｂ－７", "ab-9", "AB-7", "ＡＢ－９"),
])
def test_unseen_unicode_identifiers(name_a, name_b, query_a, query_b):
    answer = f"🪴 {name_a}는 거실에는 권하지 않지만 {name_b}는 거실용으로 추천합니다."
    for name, label in ((query_a, "negative"), (query_b, "positive")):
        verdict = Analyzer().predict_answer_verdict(f"{name}는 넓은 거실에 적합한가요?", answer)
        assert verdict["label"] == label
        assert all(answer[s["start"]:s["end"]] == s["text"] for s in verdict["evidence_spans"])


@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_long_input_selects_authors_conclusion_in_any_position(where):
    q = "이 이어폰은 회의용으로 어떤가요?"
    verdict = "저는 회의용으로 이 이어폰을 추천합니다."
    background = "설명서에는 충전 방법이 나와 있습니다. " * 40
    passages = {
        "start": verdict + " " + background, "end": background + verdict,
        "middle": background + verdict + " " + background,
    }
    answer = passages[where]
    pred = Analyzer().predict_answer_verdict(q, answer, long_input=True)
    assert pred["long_input_used"] and pred["label"] == "positive"
    assert any("추천" in span["text"] for span in pred["evidence_spans"])


@pytest.mark.parametrize("query,answer,label", [
    ("이 이어폰은 어떤가요?", "일부 후기는 별로라고 했지만, 직접 비교한 결과 목소리가 선명해서 회의용으로 추천합니다.", "positive"),
    ("How do I replace the filter?", "Turn off the fan. Remove the old filter and install a new one.", "neutral"),
    ("필터는 어떻게 교체하나요?", "전원을 끄고 덮개를 연 뒤 새 필터를 끼우세요.", "neutral"),
    ("A와 B 중 어느 쪽이 낫나요?", "A는 가볍고 B는 오래 갑니다. 이동성과 사용 시간 중 무엇이 중요한지에 따라 달라집니다.", "neutral"),
    ("이 모델은 어떤가요?", "어떤 모델을 말씀하시는지 알려주세요.", None),
    ("이 모델은 어떤가요?", "…", None),
])
def test_procedure_balance_attribution_and_unresolved(query, answer, label):
    result = Analyzer().predict_answer_verdict(query, answer)
    assert result["label"] == label
    assert result["status"] == ("classified" if label else "needs_review")


@pytest.mark.parametrize("usage,label", [("회의", "positive"), ("야외", "negative")])
def test_same_answer_changes_with_queried_use(usage, label):
    answer = "야외에서는 권하지 않지만 회의용으로는 추천합니다."
    result = Analyzer().predict_answer_verdict(f"이 장비는 {usage}용으로 어떤가요?", answer)
    assert result["label"] == label
    assert usage in result["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer,label,phrase", [
    ("저는 이 모델을 권할 수 없습니다.", "negative", "권할 수 없습니다"),
    ("저는 이 모델을 추천하지 않는 것은 아닙니다.", "positive", "추천하지 않는 것은 아닙니다"),
    ("나쁘지 않아요.", "positive", "나쁘지 않아요"),
    ("매일 쓰신다면, 이 제품을 고르겠습니다.", "positive", "매일 쓰신다면, 이 제품을 고르겠습니다"),
    ("풀사이즈가 필요하다면 다른 제품을 찾겠습니다.", "negative", "다른 제품을 찾겠습니다"),
    ("I would not buy it.", "negative", "not buy"),
    ("لا أنصح به.", "negative", "لا أنصح"),
    ("ไม่แนะนำ", "negative", "ไม่แนะนำ"),
])
def test_negation_choice_and_conditional_evidence(answer, label, phrase):
    verdict = Analyzer().predict_answer_verdict("이 모델은 어떤가요?", answer)
    assert verdict["label"] == label
    assert phrase in verdict["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer", [
    "후기는 좋다고 했습니다.", "친구가 “꼭 추천합니다”라고 합니다.",
    "후기에 따르면 “꼭 추천합니다", "> 저는 꼭 추천합니다.\n",
])
def test_attribution_alone_leaves_author_stance_unresolved(answer):
    assert Analyzer().predict_answer_verdict("A는 어떤가요?", answer)["status"] == "needs_review"


@pytest.mark.parametrize("product,expected", [("A", "negative"), ("B", "positive"), ("C", None)])
def test_explicit_comparison_and_unrelated_target(product, expected):
    answer = "A보다 B를 추천합니다."
    result = Analyzer().predict_answer_verdict(f"{product}는 어떤가요?", answer)
    assert result["label"] == expected
    if expected:
        assert "A보다 B" in result["evidence_spans"][0]["text"]


def test_punctuation_free_answer_retains_context_and_negation_across_length_boundary():
    answer = " " * 1019 + "추천하지 않습니다"
    result = Analyzer(max_chars=128).predict_answer_verdict("A는 어떤가요?", answer, long_input=True)
    assert result["label"] == "negative"
    assert result["evidence_spans"][0]["text"] == "추천하지 않습니다"


def test_decimal_and_decomposed_hangul_source_coordinates():
    from unicodedata import normalize
    answer = "🪴 " + normalize("NFD", "달빛은 권하지 않습니다") + "."
    verdict = Analyzer().predict_answer_verdict(normalize("NFD", "달빛은 어떤가요?"), answer)
    span, = verdict["evidence_spans"]
    assert verdict["label"] == "negative"
    assert span["text"] == answer[span["start"]:span["end"]]
    assert normalize("NFD", "권하지 않습니다") in span["text"]
    weight = Analyzer().predict_answer_verdict("무게가 얼마인가요?", "제품의 무게는 1.4kg입니다.")
    assert weight["label"] == "neutral"
    assert "1.4kg" in weight["evidence_spans"][0]["text"]


@pytest.mark.parametrize("query,answer,label", [
    ("이 망원경은 어떤가요?", "손잡이가 단단해서 추천합니다.", "positive"),
    ("이 분쇄기는 어떤가요?", "가루가 잘 모입니다. 저는 고르겠습니다.", "positive"),
    ("이 머그잔은 어떤가요?", "뚜껑이 새서 권하지 않습니다.", "negative"),
    ("이 화분의 크기는 어떤가요?", "받침대의 지름은 본체와 다릅니다.", "neutral"),
    ("라일락은 어떤가요?", "은하수를 추천합니다.", None),
    ("어느 제품인지 알 수 있나요?", "정확히 어떤 기종인지 확인해 주세요.", None),
])
def test_causal_noun_is_not_a_new_recommendation_target(query, answer, label):
    verdict = Analyzer().predict_answer_verdict(query, answer)
    assert verdict["label"] == label


@pytest.mark.parametrize("aspect,label", [("화면", "positive"), ("가격", "negative")])
def test_query_aspect_selects_relevant_judgment(aspect, label):
    answer = "화면은 선명하지만 가격은 비쌉니다."
    result = Analyzer().predict_answer_verdict(f"이 단말기의 {aspect}은 어떤가요?", answer)
    assert result["label"] == label
    assert aspect in result["evidence_spans"][0]["text"]


def test_separate_paragraph_does_not_inherit_an_alternative_as_its_subject():
    answer = "B를 추천합니다.\n\n제 결론은 권하지 않는다는 것입니다."
    result = Analyzer().predict_answer_verdict("A는 어떤가요?", answer)
    assert result["label"] == "negative"


@pytest.mark.parametrize("query,label,evidence", [
    ("A는 B보다 나은가요?", "negative", "A는 권하지 않습니다"),
    ("B는 A보다 나은가요?", "positive", "B를 추천합니다"),
    ("B보다 A가 나은가요?", "negative", "A는 권하지 않습니다"),
    ("솔빛은 B보다 나은가요?", "negative", "솔빛은 권하지 않습니다"),
])
def test_comparative_question_subject(query, label, evidence):
    subject = "솔빛은" if "솔빛" in query else "A는"
    answer = f"{subject} 권하지 않습니다. B를 추천합니다."
    verdict = Analyzer().predict_answer_verdict(query, answer)
    assert verdict["label"] == label
    assert evidence in verdict["evidence_spans"][0]["text"]


@pytest.mark.parametrize("query,answer,label", [
    ("회의용으로 어떤가요?", "회의에서는 음질이 좋지만, 결론적으로 권하지 않습니다.", "negative"),
    ("회의용으로 어떤가요?", "회의에서는 소음이 크지만 결론적으로 추천합니다.", "positive"),
    ("회의용으로 어떤가요?", "결론적으로 권하지 않습니다. 회의에서는 음질이 좋습니다.", "negative"),
    ("회의용으로 어떤가요?", "회의에서는 음질이 좋습니다. 무게는 200g입니다. 결론적으로 권하지 않습니다.", "negative"),
    ("회의용으로 어떤가요?", "회의용으로는 추천합니다. 전반적으로 권하지 않습니다.", "positive"),
    ("회의용으로 어떤가요?", "회의에서는 음질이 좋지만 야외용으로는 권하지 않습니다.", "positive"),
    ("A는 회의용으로 어떤가요?", "A는 회의용으로 좋지만 결론적으로 B는 권하지 않습니다.", "positive"),
])
def test_conclusion_applies_to_same_target_and_use(query, answer, label):
    verdict = Analyzer().predict_answer_verdict(query, answer)
    assert verdict["label"] == label
    if "결론적으로" in answer and "B는" not in answer:
        assert "결론적으로" in verdict["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer,label", [
    ("이 모델은 추천을 안 합니다.", "negative"),
    ("이 모델은 추천은 하지 않습니다.", "negative"),
    ("저는 구매를 권장하지 않습니다.", "negative"),
    ("이 모델은 추천을 못 하겠습니다.", "negative"),
    ("이 모델은 추천을 안 하는 것은 아닙니다.", "positive"),
])
def test_nominalized_negation_includes_verb_in_verdict_evidence(answer, label):
    result = Analyzer().predict_answer_verdict("이 모델은 어떤가요?", answer)
    assert result["label"] == label
    span, = result["evidence_spans"]
    assert span["text"].endswith(answer.rstrip(".").split()[-1])


@pytest.mark.parametrize("answer", [
    "A가 좋은지는 모르겠습니다.", "A가 좋은지 나쁜지 판단하기 어렵습니다.",
    "A를 추천할 수 있을지는 판단하기 어렵습니다.", "A의 추천 여부는 아직 모르겠습니다.",
])
def test_uncertain_embedded_judgment(answer):
    result = Analyzer().predict_answer_verdict("A는 어떤가요?", answer)
    assert result["status"] == "needs_review"
    assert result["label"] is None


@pytest.mark.parametrize("answer,label", [
    ("A가 좋은지는 모르겠지만 직접 써 본 B는 추천합니다.", "positive"),
    ("B는 추천합니다. A가 좋은지는 모르겠습니다.", "positive"),
])
def test_uncertainty_leaves_independent_stance_intact(answer, label):
    assert Analyzer().predict_answer_verdict("B는 어떤가요?", answer)["label"] == label


@pytest.mark.parametrize("answer,label", [
    ("“A를 추천합니다”라는 의견에 동의합니다.", "positive"),
    ("“A를 추천합니다”라는 의견에 동의하지 않습니다.", None),
    ("“A를 추천합니다”라는 의견에 공감할 수 없습니다.", None),
    ("친구는 “A를 추천합니다”라는 의견에 동의합니다.", None),
    ("A를 추천한다는 후기에 저는 안 동의합니다.", None),
    ("“A를 추천합니다”라는 의견에 동의하지 않습니다. 저는 A를 비추천합니다.", "negative"),
    ("일부 후기는 A를 추천한다고 하지만 저는 권하지 않습니다.", "negative"),
])
def test_author_must_endorse_quoted_judgment(answer, label):
    result = Analyzer().predict_answer_verdict("A는 어떤가요?", answer)
    assert result["label"] == label
    if label is None:
        assert result["status"] == "needs_review"


@pytest.mark.parametrize("answer", [
    "실내에서만 A를 추천합니다.", "A는 추천합니다. 단, 실내에서만 쓰는 경우에 한합니다.",
    "A는 추천합니다, 다만 실내에서만 사용하세요.",
])
@pytest.mark.parametrize("use,label", [("거실", "positive"), ("야외", "negative"), ("독서", None)])
def test_only_for_a_use_requires_inclusion_or_explicit_conflict(answer, use, label):
    verdict = Analyzer().predict_answer_verdict(f"A는 {use}에서 쓰기에 어떤가요?", answer)
    assert verdict["label"] == label
    if label:
        text = verdict["evidence_spans"][0]["text"]
        assert "추천" in text and "실내에서만" in text
        assert text in answer


def test_postposed_condition_names_a_different_target():
    answer = "A를 추천합니다. 단, B는 실내에서만 사용하세요."
    verdict = Analyzer().predict_answer_verdict("A는 야외에서 쓰기에 어떤가요?", answer)
    assert verdict["label"] == "positive"
    assert "B" not in verdict["evidence_spans"][0]["text"]


@pytest.mark.parametrize("answer,label", [
    ("전원을 끄고 덮개를 연 뒤 새 필터를 끼우세요. 감사합니다.", "neutral"),
    ("어떤 모델을 말씀하시는지 알려주세요. 감사합니다.", None),
    ("읽어 주셔서 고맙습니다.", None),
    ("추천합니다. 감사합니다.", "positive"),
])
def test_polite_reply_closing_is_not_a_product_opinion(answer, label):
    result = Analyzer().predict_answer_verdict("이 모델은 어떤가요?", answer)
    assert result["label"] == label
    assert all("감사" not in span["text"] and "고맙" not in span["text"] for span in result["evidence_spans"])


def test_favorable_attribute_in_a_trailing_condition_is_still_a_condition():
    answer = "A를 추천합니다. 단, 가격이 저렴한 경우에만요."
    result = Analyzer().predict_answer_verdict("A는 어떤가요?", answer)
    span, = result["evidence_spans"]
    assert result["label"] == "positive"
    assert "가격이 저렴한 경우에만" in answer[span["start"]:span["end"]]


def test_postposed_condition_does_not_cross_a_paragraph():
    answer = "A를 추천합니다.\n\n실내에서만 쓰는 경우에 한합니다."
    verdict = Analyzer().predict_answer_verdict("A는 야외에서 어떤가요?", answer)
    assert verdict["label"] == "positive"
    assert "실내" not in verdict["evidence_spans"][0]["text"]


def test_reader_thanks_does_not_hide_a_target_specific_opinion():
    result = Analyzer().predict_answer_verdict("이 장비는 어때요?", "추천하지 않습니다. 읽어 주셔서 감사합니다🙏")
    assert result["label"] == "negative"
    assert [s["text"] for s in result["evidence_spans"]] == ["추천하지 않습니다"]


@pytest.mark.parametrize("query,answer,label,phrase", [
    ("이 영화는 어때?", "보는 내내 슬프고 마음이 무거웠어요. 꼭 추천합니다.", "positive", "꼭 추천합니다"),
    ("주 4일제 도입에 대해 어떻게 생각해?", "저는 주 4일제 도입에 찬성합니다.", "positive", "찬성합니다"),
    ("주 4일제 도입에 대해 어떻게 생각해?", "주 4일제는 일주일에 나흘 근무하는 제도입니다.", "neutral", "제도입니다"),
    ("주 4일제 도입에 대해 어떻게 생각해?", "저는 주 4일제 도입에 반대합니다.", "negative", "반대합니다"),
    ("기본소득에 대해 어떻게 생각해?", "기본소득에 찬성하지만 정년연장에 반대합니다.", "positive", "기본소득에 찬성"),
    ("정년연장에 대해 어떻게 생각해?", "기본소득에 찬성하지만 정년연장에 반대합니다.", "negative", "정년연장에 반대"),
    ("이 제품은 어떤가요?", "무게는 200g입니다.", "neutral", "200g"),
])
def test_whole_answer_assesses_the_requested_subject(query, answer, label, phrase):
    verdict = Analyzer().predict_answer_verdict(query, answer)
    assert verdict["label"] == label
    assert any(phrase in span["text"] for span in verdict["evidence_spans"])
    for span in verdict["evidence_spans"]:
        assert answer[span["start"]:span["end"]] == span["text"]


@pytest.mark.parametrize("answer", [
    "주 4일제", "주 4일제 반대 의견을 검토 중입니다.", "저는 아직 찬성하지 않습니다.",
    "저는 반대하지 않습니다.", "저는 찬성하지 못합니다.", "아직 반대하기 어렵습니다.",
    "주민들은 주 4일제 도입에 찬성합니다.",
    "친구가 “반대합니다”라고 했습니다.", "찬성할지는 잘 모르겠습니다.",
    "찬성합니다라는 문구를 입력해 보세요.",
])
def test_policy_topic_and_reported_stance_do_not_supply_an_author_stance(answer):
    verdict = Analyzer().predict_answer_verdict("주 4일제 도입에 대해 어떻게 생각해?", answer)
    assert verdict["label"] not in ("positive", "negative")
    if answer.startswith("주 4일제"):
        assert verdict["status"] == "needs_review"


@pytest.mark.parametrize("query,answer,label", [
    ("이 영화는 어때?", "보는 내내 슬프고 마음이 무거웠어요. 꼭 추천하지 않습니다.", "negative"),
    ("A는 어때?", "보는 내내 마음이 무거웠어요. 대신 B를 추천합니다.", None),
    ("A는 어때?", "처음에는 A를 추천했지만, 결론적으로 A는 별로입니다.", "negative"),
    ("A는 어때?", "처음에는 A를 추천하지 않았지만, 결론적으로 A는 훌륭합니다.", "positive"),
    ("A는 어때?", "A를 추천합니다. 결론적으로 B는 별로입니다.", "positive"),
    ("A는 어때?", "A를 추천합니다. 결론적으로 A의 가격은 비쌉니다.", "positive"),
    ("A는 독서용으로 어때?", "A는 독서용으로 추천합니다. 결론적으로 A는 야외용으로 별로입니다.", "positive"),
])
def test_final_assessment_applies_to_the_question_subject(query, answer, label):
    assert Analyzer().predict_answer_verdict(query, answer)["label"] == label


@pytest.mark.parametrize("answer,label", [
    ("저는 중립입니다.", "neutral"),
    ("이 영화에 대해서는 중립적인 입장입니다.", "neutral"),
    ("제 입장은 긍정적입니다.", "positive"),
    ("제 평가는 긍정적입니다.", "positive"),
    ("이 영화는 전반적으로 부정적입니다.", "negative"),
    ("저는 이 영화를 부정적으로 평가합니다.", "negative"),
    ("이 영화를 긍정적으로 평가합니다.", "positive"),
    ("전반적으로 부정적입니다.", "negative"),
    ("평론가들은 이 영화를 긍정적으로 평가합니다.", None),
    ("중립적인 입장인지 말씀해 주세요.", None),
    ("관객들은 중립적인 입장입니다.", None),
])
def test_author_explicit_overall_assessment(answer, label):
    assert Analyzer().predict_answer_verdict("이 영화는 어때?", answer)["label"] == label


def test_quantity_with_a_possessive_particle_is_still_a_factual_reply():
    verdict = Analyzer().predict_answer_verdict("상자의 구성은?", "상자에는 5개의 칸이 있습니다.")
    assert verdict["label"] == "neutral"
