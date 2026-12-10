from dataclasses import replace
import json

import pytest

from senti_lens import Analyzer, evaluate
from senti_lens.analyzer import _Analysis
from senti_lens.data import Evaluation, Example, Span, VerdictAnnotation


def example(group, query, answer, label=None, *, status="classified", evidence=(), observation=None):
    return Example(query, answer, None, None, "en", "en" if answer else None, group,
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


def test_offset_metrics_and_unreviewed_mask(monkeypatch):
    row = example("a", "Question?", "abcdefgh", "positive", evidence=(Span("answer", 0, 5), Span("answer", 3, 8)))
    target = Span("query", 0, 8)
    hit = Evaluation(target, None, Span("answer", 0, 5), "positive")
    wrong = Evaluation(target, None, Span("answer", 1, 6), "positive")
    row = replace(row, query_sentiment="negative", query_holder="self", evaluations=(hit,), query_only_target=True)
    analyzer = Analyzer()
    calls = []
    def analyze(query, answer, *, long_input):
        calls.append((query, answer))
        return _Analysis("negative", [hit, wrong], {
            "status": "classified", "label": "positive", "reason": "author_opinion",
            "evidence_spans": [{"start": 1, "end": 6}], "long_input_used": False,
        }, {})
    monkeypatch.setattr(analyzer, "_analyze", analyze)
    report = evaluate(analyzer, [row, replace(row, observation_id="other", query_sentiment=None,
                                              evaluations=None, query_only_target=None, answer_verdict=None)])
    assert calls == [(row.query, row.answer)]
    assert report["answer_verdict"]["evidence"]["exact_answers"] == 0
    assert report["answer_verdict"]["evidence"]["character_overlap"]["recall"] == 5/8
    scores = report["languages"]["en"]
    assert scores["query"]["by_holder"]["self"]["labels"]["negative"]["matched"] == 1
    assert scores["answer"]["inference"]["query_only_target"]["f1"] == pytest.approx(2/3)


def test_oversize_inputs_record_failures_without_losing_query_or_next_row():
    first = replace(example("a", "A?", "I recommend it.", "positive"), query_sentiment="neutral", evaluations=())
    second = example("b", "B?", None, status="unavailable")
    result = evaluate(Analyzer(max_chars=2), [first, second])
    assert result["languages"]["en"]["query"]["examples"] == 1
    assert result["length_failures"]["answer"] == {"en": 1}
    assert result["answer_verdict"]["status_counts"] == {"failed": 1, "unavailable": 1}
    assert result["answer_verdict"]["group_mae_pp"] is None


def test_scoring_never_changes_inference_and_gold_is_not_an_input():
    analyzer = Analyzer()
    row = example("new", "A는 어떤가요?", "A를 추천합니다.", "negative")
    before = analyzer.predict_answer_verdict(row.query, row.answer)
    assert before["label"] == "positive"
    assert evaluate(analyzer, [row])["answer_verdict"]["polarity_reversals"]["total"] == 1
    assert analyzer.predict_answer_verdict(row.query, row.answer) == before


@pytest.mark.parametrize("field,value,error", [
    ("target", Span("query", 2, 3), "target must satisfy"),
    ("aspect", Span("article", 0, 1), "aspect.source"),
    ("evidence", Span("query", 0, 1), "evidence.source"),
    ("sentiment", "mixed", "sentiment"),
])
def test_invalid_direct_annotations_rejected_before_scoring(field, value, error, monkeypatch):
    good = example("ok", "Q", "good", "positive")
    record = replace(Evaluation(None, None, Span("answer", 0, 4), "positive"), **{field: value})
    invalid = replace(good, group_id="invalid", evaluations=(record,))
    analyzer = Analyzer()
    monkeypatch.setattr(analyzer, "_analyze", lambda *args, **kwargs: pytest.fail("analyze called"))
    with pytest.raises(ValueError, match=error):
        evaluate(analyzer, [good, invalid])


def test_complementary_rows_count_once_and_ties_mask_only_question():
    first = replace(example("g", "A?", "Great.", "positive"), query_sentiment="neutral")
    second = replace(first, query_sentiment=None, evaluations=())
    tied = replace(first, query="B?", query_sentiment=None, query_review="tie", evaluations=())
    report = evaluate(Analyzer(), [first, second, tied])
    assert report["answer_verdict"]["total_observations"] == 2
    assert report["languages"]["en"]["query"]["examples"] == 1
    assert report["languages"]["en"]["answer"]["inference"]["all"]["samples"] == 2
