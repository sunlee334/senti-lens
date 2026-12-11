from dataclasses import replace
import json

import pytest

from senti_lens import Analyzer, evaluate
from senti_lens.data import Example, Span, VerdictAnnotation


def example(group, query, answer, label=None, *, status="classified", evidence=(), observation=None):
    return Example(query, answer, "en", "en" if answer else None, group,
                   answer_verdict=VerdictAnnotation(status, label, evidence), observation_id=observation)


def test_review_metrics_use_reviewed_denominators_and_equal_query_weights():
    # A has two independently recorded positive predictions but one negative reference.
    a = example("a", "How is it?", "I recommend it.", "positive", observation="1")
    b = example("b", "How is this?", None, status="unavailable")
    rows = [a, replace(a, observation_id="2", answer_verdict=VerdictAnnotation("classified", "negative")),
            replace(a, observation_id="3", answer_verdict=None), b]
    report = evaluate(Analyzer(), rows)["answer_verdict"]
    assert (report["total_observations"], report["total_answers"], report["reviewed_answers"],
            report["classified"], report["gold_classified"]) == (4, 3, 2, 2, 2)
    assert report["labels"]["positive"]["precision"] == 0.5
    assert report["polarity_reversals"]["negative_to_positive"] == 1
    assert report["label_proportions"]["positive"]["difference_pp"] == 50
    assert report["groups"]["b"]["classified"] == 0
    assert report["groups_with_ratios"] == 1
    assert report["group_mae_pp"] == pytest.approx(100 / 3)
    assert report["abstention_rate"] == 0
    assert report["macro_f1"] is None
    json.dumps(report, allow_nan=False)


def test_scores_only_reviewed_replies_to_the_same_question():
    query = "I hate this. How is A?"
    positive = example("g", query, "I recommend it.", "positive", observation="1")
    negative = example("g", query, "I would not buy it.", "negative", observation="2")
    query_only = replace(positive, group_id="question", query="I am delighted.", answer=None,
                         answer_language=None, answer_verdict=None)
    report = evaluate(Analyzer(), [positive, negative, query_only])
    assert set(report) == {"answer_verdict"}
    scores = report["answer_verdict"]
    assert "supported" not in scores
    assert scores["total_observations"] == 3
    assert scores["reviewed_observations"] == 2
    for label in ("positive", "negative"):
        assert scores["groups"]["g"]["labels"][label]["matched"] == 1


def test_offset_metrics_and_unreviewed_mask(monkeypatch):
    row = example("a", "Question?", "abcdefgh", "positive", evidence=(Span("answer", 0, 5), Span("answer", 3, 8)))
    analyzer = Analyzer()
    calls = []

    def predict(query, answer, *, long_input):
        calls.append((query, answer))
        return {"status": "classified", "label": "positive", "reason": "author_assessment",
                "evidence_spans": [{"start": 1, "end": 6}], "long_input_used": False}

    monkeypatch.setattr(analyzer, "predict_answer_verdict", predict)
    report = evaluate(analyzer, [row, replace(row, observation_id="other", answer_verdict=None)])
    assert calls == [(row.query, row.answer)]
    assert report["answer_verdict"]["evidence"]["exact_answers"] == 0
    assert report["answer_verdict"]["evidence"]["character_overlap"]["recall"] == 5/8


def test_oversize_inputs_record_failures_without_losing_next_row():
    first = example("a", "A?", "I recommend it.", "positive")
    second = example("b", "B?", None, status="unavailable")
    result = evaluate(Analyzer(max_chars=2), [first, second])
    assert result["answer_verdict"]["status_counts"] == {"failed": 1, "unavailable": 1}
    assert result["answer_verdict"]["group_mae_pp"] is None


def test_scoring_never_changes_inference_and_gold_is_not_an_input():
    analyzer = Analyzer()
    row = example("new", "A는 어떤가요?", "A를 추천합니다.", "negative")
    before = analyzer.predict_answer_verdict(row.query, row.answer)
    assert before["label"] == "positive"
    assert evaluate(analyzer, [row])["answer_verdict"]["polarity_reversals"]["total"] == 1
    assert analyzer.predict_answer_verdict(row.query, row.answer) == before


def test_decision_quality_compares_only_reference_labelled_answers():
    rows = [
        example("a", "A?", "I recommend it.", "positive"),
        example("b", "A?", "I recommend it.", "negative"),
        example("c", "A?", "…", "neutral"),
        example("d", "A?", "I recommend it.", status="needs_review"),
        example("e", "A?", None, status="unavailable"),
        replace(example("f", "A?", "I recommend it.", "positive"), answer_verdict=None),
    ]
    report = evaluate(Analyzer(), rows)["answer_verdict"]
    assert report["decision_quality"] == {
        "labelled": 3, "decided": 2, "correct": 1, "coverage": 2/3,
        "accuracy": 1/3, "accuracy_when_decided": 1/2,
        "reference_needs_review": 1, "classified_on_review": 1,
    }
    assert report["groups"]["c"]["decision_quality"]["accuracy_when_decided"] is None
    assert report["groups"]["d"]["decision_quality"]["coverage"] is None
    assert report["groups"]["f"]["decision_quality"]["accuracy"] is None


@pytest.mark.parametrize("evidence,error", [
    ((Span("query", 0, 1),), "evidence_spans.source"),
    ((Span("answer", 1, 6),), "must satisfy"),
    ((Span("answer", 0, 1), Span("answer", 0, 1)), "duplicate"),
    ([Span("answer", 0, 1)], "tuple"),
])
def test_invalid_direct_annotations_rejected_before_scoring(evidence, error, monkeypatch):
    good = example("ok", "Q", "good", "positive")
    invalid = replace(good, group_id="invalid", answer_verdict=VerdictAnnotation("classified", "positive", evidence))
    analyzer = Analyzer()
    monkeypatch.setattr(analyzer, "predict_answer_verdict", lambda *args, **kwargs: pytest.fail("analyze called"))
    with pytest.raises(ValueError, match=error):
        evaluate(analyzer, [good, invalid])
