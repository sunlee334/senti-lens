import json

import pytest

from senti_lens.data import Evaluation, Example, Span
from senti_lens.evaluation import evaluate
from senti_lens.model import RoleProposals, SPAN_ROLES


def example(query, **overrides):
    fields = dict(query=query, answer=None, query_sentiment=None, evaluations=None,
                  query_language="en", answer_language=None, group_id=query,
                  query_holder=None, answer_kind=None)
    fields.update(overrides)
    return Example(**fields)


class FixedPredictor:
    def __init__(self, sentiments, outputs=None, *, answer_trained=True, proposals=None):
        self.sentiments = sentiments
        self.outputs = outputs or {}
        self.answer_trained = answer_trained
        self.proposals = proposals or {}
        self.proposal_calls = []
        self.training_groups = ("train-group",)
        self.calls = []

    def proposal_spans(self, query, answer):
        assert self.answer_trained and answer is not None
        self.proposal_calls.append((query, answer))
        return self.proposals.get(query, {role: RoleProposals((), ()) for role in SPAN_ROLES})

    def predict_records(self, query, answer, *, gold_evidence=None, gold_links=None,
                        gold_evidence_forced=None):
        assert self.answer_trained or answer is None
        self.calls.append((query, answer, gold_evidence, gold_links, gold_evidence_forced))
        mode = "inference"
        if gold_links is not None:
            mode = "gold_links"
        elif gold_evidence is not None:
            mode = "gold_evidence"
        elif gold_evidence_forced is not None:
            mode = "gold_evidence_forced"
        records = self.outputs.get((query, mode), [])
        return self.sentiments[query], records if answer is not None else None


def test_exact_position_matching_duplicate_predictions_and_blind_oracles():
    target_a = Span("query", 0, 1)
    target_b = Span("query", 2, 3)
    first = Span("answer", 0, 4)
    second = Span("answer", 5, 9)
    a = Evaluation(target_a, None, first, "positive")
    b = Evaluation(target_b, None, first, "negative")
    unknown = Evaluation(None, None, second, "neutral")
    wrong_target = Evaluation(None, None, first, "negative")
    wrong_position = Evaluation(None, None, first, "neutral")
    query = "A B"
    row = example(query, answer="fine fine", answer_language="ko", query_sentiment="neutral",
                  evaluations=(a, b, unknown), query_only_target=True)
    predictor = FixedPredictor({query: "neutral"}, {
        (query, "inference"): [a, a, wrong_target, wrong_position],
        (query, "gold_evidence"): [a, b, unknown],
        (query, "gold_evidence_forced"): [a],
        (query, "gold_links"): [a, b, Evaluation(None, None, second, "positive")],
    })

    scores = evaluate(predictor, [row])["languages"]
    assert scores["en"]["query"]["examples"] == 1
    assert scores["ko"]["query"]["examples"] == 0
    conditions = scores["ko"]["answer"]
    all_scores = conditions["inference"]["all"]
    assert (all_scores["matched"], all_scores["predicted"], all_scores["gold"]) == (1, 4, 3)
    assert all_scores["f1"] == pytest.approx(2 / 7)
    assert conditions["inference"]["query_only_target"] == all_scores
    assert conditions["gold_evidence"]["all"]["f1"] == 1
    assert conditions["gold_evidence_forced"]["all"]["f1"] == 0.5
    assert conditions["gold_links"]["all"]["f1"] == pytest.approx(2 / 3)
    normal, fixed_evidence, forced, fixed_links = predictor.calls
    assert normal[2:] == (None, None, None)
    assert fixed_evidence[2:] == ((first, second), None, None)
    assert forced[2:] == (None, None, (first, second))
    assert fixed_links[2] == (first, second)
    assert set(fixed_links[3]) == {(target_a, None, first), (target_b, None, first),
                                   (None, None, second)}


def test_heldout_query_metrics_and_unreviewed_answer_mask():
    rows = [
        example("a", query_sentiment="positive", query_holder="self"),
        example("b", query_sentiment="negative", query_holder="both"),
        example("c", query_sentiment="neutral", query_holder="other", answer="unreviewed",
                answer_language="th"),
        example("excluded", query_language="mixed"),
    ]
    predictor = FixedPredictor({"a": "positive", "b": "positive", "c": "neutral"})
    scores = evaluate(predictor, iter(rows))["languages"]
    assert set(scores) == {"en", "ko", "ar", "th", "mixed"}
    query = scores["en"]["query"]
    assert query["macro_f1"] == pytest.approx((2 / 3 + 0 + 1) / 3)
    assert query["labels"]["negative"]["recall"] == 0
    assert query["labels"]["negative"]["precision"] is None
    assert query["by_holder"]["both"]["examples"] == 1
    assert query["by_holder"]["both"]["macro_f1"] is None
    assert scores["mixed"]["query"]["examples"] == 0
    assert scores["th"]["answer"]["inference"]["all"]["samples"] == 0
    assert predictor.calls == [(r.query, None, None, None, None) for r in rows[:3]]
    json.dumps(scores, allow_nan=False)


def test_empty_answers_and_factual_denominator():
    spurious = Evaluation(None, None, Span("answer", 0, 1), "negative")
    rows = [
        example("fact", answer="1 kg", answer_language="ar", evaluations=(), answer_kind="factual_only"),
        example("reported", answer="Someone said that", answer_language="ar", evaluations=()),
        example("query missing", query_language="ar"),
    ]
    predictor = FixedPredictor({"fact": "neutral", "reported": "neutral"},
                               {("fact", "inference"): [spurious]})
    scores = evaluate(predictor, rows)["languages"]["ar"]["answer"]
    normal = scores["inference"]
    assert normal["all"]["gold"] == 0
    assert normal["all"]["samples"] == 2
    assert normal["all"]["f1"] == 0
    assert normal["factual_only"] == {
        "samples": 1, "false_positive_answers": 1, "false_positive_rate": 1.0
    }
    assert normal["query_only_target"]["f1"] is None
    assert scores["gold_evidence"]["all"]["f1"] is None
    assert scores["gold_links"]["factual_only"]["false_positive_rate"] == 0
    assert predictor.calls[1][2:] == ((), None, None)
    assert predictor.calls[2][2:] == (None, None, ())
    assert predictor.calls[3][2:] == ((), (), None)


def test_query_only_slice_uses_reviewed_mentions_including_aliases():
    query = "A?"
    record = Evaluation(Span("query", 0, 1), None, Span("answer", 0, 4), "positive")
    rows = [
        example(query, answer="Absolutely great", answer_language="en", evaluations=(record,),
                query_only_target=True),
        example(query, answer="Alpha was great", answer_language="en", evaluations=(record,),
                query_only_target=False),
        example(query, answer="Very good", answer_language="en", evaluations=(record,)),
    ]
    normal = evaluate(FixedPredictor({query: "neutral"}), rows)["languages"]["en"]["answer"]["inference"]
    assert normal["all"]["gold"] == 3
    assert normal["query_only_target"]["samples"] == 1


def test_query_only_checkpoint_skips_reviewed_answers_and_answer_only_rows():
    rows = [
        example("scored", query_sentiment="neutral", answer="reviewed",
                answer_language="ko", evaluations=()),
        example("answer only", answer="reviewed", answer_language="en", evaluations=()),
    ]
    predictor = FixedPredictor({"scored": "neutral"}, answer_trained=False)
    languages = evaluate(predictor, rows)["languages"]
    assert predictor.calls == [("scored", None, None, None, None)]
    assert predictor.proposal_calls == []
    assert languages["en"]["query"]["labels"]["neutral"]["matched"] == 1
    assert all(row["answer"] is None and row["proposal_recall"] is None for row in languages.values())


def test_proposal_recall_counts_unique_nonnull_spans_per_example_and_role():
    a, b = Span("query", 0, 1), Span("query", 2, 3)
    e1, e2 = Span("answer", 0, 1), Span("answer", 2, 3)
    rows = [example(q, answer="X Y", answer_language="ko", evaluations=(
        Evaluation(a, None, e1, "neutral"), Evaluation(a, None, e2, "positive"),
        Evaluation(b, None, e2, "negative"), Evaluation(None, None, e1, "neutral"),
    )) for q in ("A B", "C D")]
    predictor = FixedPredictor({"A B": "neutral", "C D": "neutral"}, proposals={
        "A B": {
            "target": RoleProposals((a, b), (a,)), "aspect": RoleProposals((a,), (a,)),
            "evidence": RoleProposals((e2,), ()),
        }
    })
    scores = evaluate(predictor, rows)["languages"]
    recall = scores["ko"]["proposal_recall"]
    assert recall["target"] == {
        "gold": 4, "top_k_matched": 2, "accepted_matched": 1,
        "top_k_recall": 0.5, "accepted_recall": 0.25,
    }
    assert recall["evidence"]["gold"] == 4
    assert recall["evidence"]["top_k_matched"] == 1
    assert recall["evidence"]["accepted_recall"] == 0
    assert recall["aspect"]["gold"] == 0 and recall["aspect"]["accepted_recall"] is None
    assert scores["en"]["proposal_recall"]["target"]["gold"] == 0
    assert predictor.proposal_calls == [("A B", "X Y"), ("C D", "X Y")]


def test_group_overlap_fails_before_any_predictions():
    rows = [example("before", query_sentiment="neutral"), example("translation", group_id="train-group")]
    predictor = FixedPredictor({})
    with pytest.raises(ValueError, match="train-group"):
        evaluate(predictor, iter(rows))
    assert predictor.calls == []


def test_split_observations_and_query_tie_have_independent_denominators():
    from dataclasses import replace

    first = example("A?", answer="Fine.", answer_language="en", query_sentiment="negative")
    second = replace(first, evaluations=(), query_sentiment=None)
    tied = example("B?", answer="Good.", answer_language="en", evaluations=(), query_review="tie")
    predictor = FixedPredictor({"A?": "negative", "B?": "positive"})
    report = evaluate(predictor, iter((first, second, tied)))["languages"]["en"]
    assert report["query"]["examples"] == 1
    assert report["answer"]["inference"]["all"]["samples"] == 2


@pytest.mark.parametrize("field,value,error", [
    ("target", Span("query", 1, 2), "target must satisfy"),
    ("aspect", Span("article", 0, 1), "aspect.source"),
    ("evidence", Span("query", 0, 1), "evidence.source"),
    ("evidence", Span("answer", 0, True), "offsets must be integers"),
    ("evidence", Span("answer", 0, 1), "non-whitespace"),
    ("sentiment", "mixed", "sentiment"),
])
@pytest.mark.parametrize("entry", ["train", "evaluate"])
def test_invalid_direct_spans_rejected_before_model_use(field, value, error, entry, monkeypatch):
    from dataclasses import replace
    from senti_lens import train
    from senti_lens.model import Network

    valid = example("X", query_sentiment="positive")
    record = Evaluation(None, None, Span("answer", 1, 3), "positive")
    invalid = example("A", answer=" ok", answer_language="en",
                      evaluations=(replace(record, **{field: value}),))
    predictor = FixedPredictor({})
    monkeypatch.setattr(Network, "__init__", lambda *args, **kwargs: pytest.fail("initialized model"))
    rows = iter([valid, invalid])
    with pytest.raises(ValueError, match=error) as report:
        train(rows) if entry == "train" else evaluate(predictor, rows)
    assert "row 2" in str(report.value) and predictor.calls == []


@pytest.mark.parametrize("entry", ["train", "evaluate"])
def test_conflicting_direct_examples_do_not_reach_the_model(entry):
    from dataclasses import replace
    from senti_lens import train

    row = example("A", query_sentiment="neutral")
    for other, message in [(row, "duplicate example"), (replace(row, query_language="th"), "conflicting query_language")]:
        rows = iter((row, other))
        predictor = FixedPredictor({})
        with pytest.raises(ValueError, match=message) as report:
            train(rows) if entry == "train" else evaluate(predictor, rows)
        assert "row 1" in str(report.value) and "row 2" in str(report.value)
        assert predictor.calls == []
