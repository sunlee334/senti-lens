import json

import pytest
import torch

from senti_lens import Analyzer, evaluate, load_jsonl
from senti_lens.data import Example, Span
from senti_lens.model import Network


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        return Analyzer(Network(4, 4), {"Q": 2, "A": 3}, hidden_size=4, max_chars=8,
                        training_groups=(), answer_trained=True)


Q = Span("query", 0, 1)
A = Span("answer", 1, 2)


@pytest.mark.parametrize(("hints", "error"), [
    ({"gold_evidence": (Q,)}, "source"),
    ({"gold_evidence": (Span("answer", 0, 1),)}, "whitespace"),
    ({"gold_evidence": (Span("answer", True, 2),)}, "integers"),
    ({"gold_evidence_forced": (Span("answer", -1, 1),)}, "start"),
    ({"gold_links": ((None, None, Span("query", 0, 3)),)}, "source"),
    ({"gold_links": ((Span("query", 0, 3), None, A),)}, "start"),
    ({"gold_links": ((None, Span("other", 0, 1), A),)}, "source"),
    ({"gold_links": ((Q, None, None),)}, "Span"),
    ({"gold_links": ((Q, None, A, "positive"),)}, "tuple"),
    ({"gold_evidence": ({"source": "answer", "start": 1, "end": 2},)}, "Span"),
    ({"gold_evidence": A}, "tuple"),
    ({"gold_links": False}, "tuple"),
    ({"gold_evidence": (), "gold_links": ((Q, None, A),)}, "same evidence"),
    ({"gold_evidence": (A,), "gold_links": ()}, "same evidence"),
    ({"gold_evidence": (), "gold_evidence_forced": ()}, "combined"),
    ({"gold_evidence_forced": (A,), "gold_links": ((Q, None, A),)}, "combined"),
])
def test_invalid_direct_diagnostic_is_rejected_before_prediction(model, monkeypatch, hints, error):
    def unexpected(*args, **kwargs):
        pytest.fail("inference received invalid diagnostics")

    monkeypatch.setattr(model.network, "predict", unexpected)
    with pytest.raises(ValueError, match=error):
        model.predict_records("Q ", " A", **hints)


@pytest.mark.parametrize("hints", [{"gold_evidence": ()}, {"gold_links": ()}, {"gold_evidence_forced": ()}])
def test_even_empty_diagnostic_hints_require_an_answer(model, hints):
    with pytest.raises(ValueError, match="nonblank answer"):
        model.predict_records("Q", "  ", **hints)


def test_fixed_links_accept_consistent_or_omitted_evidence_hint(model):
    links = ((Q, None, A),)
    args = "Q ", " A"
    from_links = model.predict_records(*args, gold_links=links)
    assert from_links == model.predict_records(*args, gold_evidence=(A, A), gold_links=links)
    [record] = from_links[1]
    assert (record.target, record.aspect, record.evidence) == links[0]


def test_query_only_checkpoint_evaluates_text_within_its_own_query_limit(model, tmp_path):
    model.answer_trained = False
    model.save(tmp_path / "query.pt")
    restored = Analyzer.load(tmp_path / "query.pt")
    row = Example("Q", "answer exceeds limit", "neutral", (), "en", "ko", "holdout")
    languages = evaluate(restored, [row])["languages"]
    assert languages["en"]["query"]["examples"] == 1
    assert languages["ko"]["answer"] is None


def load_example(tmp_path, **extra):
    row = {"query": "A?", "query_language": "en", "group_id": "heldout",
           "answer": "Absolutely!", "answer_language": "en", **extra}
    path = tmp_path / "annotated.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return load_jsonl(path)[0]


def test_query_only_target_allows_unreviewed_slice_and_reviewed_mentions(tmp_path):
    link = {"target": {"source": "query", "start": 0, "end": 1}, "aspect": None,
            "evidence": {"source": "answer", "start": 0, "end": 10}, "sentiment": "positive"}
    assert load_example(tmp_path, answer_evaluations=[link]).query_only_target is None
    assert load_example(tmp_path, query_only_target=None).query_only_target is None
    for flag in (True, False):
        assert load_example(tmp_path, query_only_target=flag, answer_evaluations=[link]).query_only_target is flag
    assert load_example(tmp_path, query_only_target=False, answer_evaluations=[]).query_only_target is False


@pytest.mark.parametrize("fields", [
    {"query_only_target": True}, {"query_only_target": False}, {"query_only_target": "true"},
    {"query_only_target": 1, "answer_evaluations": []},
    {"query_only_target": True, "answer_evaluations": []},
    {"query_only_target": True, "answer_evaluations": [{
        "target": None, "aspect": None, "evidence": {"source": "answer", "start": 0, "end": 10},
        "sentiment": "positive",
    }]},
])
def test_invalid_query_only_target_annotation_reports_line(tmp_path, fields):
    with pytest.raises(ValueError, match="jsonl:1: .*query_only_target"):
        load_example(tmp_path, **fields)
