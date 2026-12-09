import json
import os
import subprocess
import sys

import pytest
import torch

from senti_lens import Analyzer, load_jsonl, train
from senti_lens.data import Evaluation, Example, Span


@pytest.fixture
def tiny_model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        examples = [
            Example("A?", "Good.", "neutral", (
                Evaluation(Span("query", 0, 1), None, Span("answer", 0, 4), "positive"),
            ), "en", "en", "train-a"),
            Example("A?", "10g.", None, (), "en", "en", "train-b"),
        ]
        yield train(examples, hidden_size=16, learning_rate=.008, epochs=32, seed=5)
    finally:
        torch.set_num_threads(threads)


def test_checkpoint_reproduces_full_records_in_a_new_process(tiny_model, tmp_path):
    model = tiny_model
    query = "A?"
    answer = "Good."
    expected = model.analyze(query, answer, include_spans=True)
    assert expected["answer_evaluations"] == [{
        "target": "A", "aspect": None, "evidence": "Good", "sentiment": "positive",
        "spans": {"target": {"source": "query", "start": 0, "end": 1}, "aspect": None,
                  "evidence": {"source": "answer", "start": 0, "end": 4}},
    }]
    assert model.analyze(query, "10g.")["answer_evaluations"] == []
    assert model.analyze(query, " \t") == model.analyze(query) == {
        "query_sentiment": expected["query_sentiment"], "answer_evaluations": None,
    }
    with pytest.raises(ValueError, match="query"):
        model.analyze("  ")
    path = tmp_path / "trained.pt"
    model.save(path)
    restored = Analyzer.load(path)
    assert restored.training_groups == {"train-a", "train-b"}
    fresh = subprocess.run(
        [sys.executable, "-m", "senti_lens.cli", "analyze", str(path), query,
         "--answer", answer, "--spans"], cwd=tmp_path, check=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True, text=True,
    )
    assert json.loads(fresh.stdout) == expected


def test_interrupted_save_preserves_previous_checkpoint(tiny_model, tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    tiny_model.save(path)
    before = path.read_bytes()

    def fail_after_partial_write(payload, destination):
        destination.write_bytes(b"partial")
        raise OSError("write failed")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="write failed"):
        tiny_model.save(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_unreviewed_answer_can_train_query_only_and_has_no_effect_on_vocabulary(tmp_path):
    row = {"group_id": "a", "query_language": "en", "answer_language": "en",
           "query": "A?", "query_sentiment": "neutral", "answer": "x" * 100}
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(row) + "\n", encoding="utf8")
    model = train(load_jsonl(data), epochs=1, max_chars=2, hidden_size=8)
    assert "x" not in model.vocabulary
    assert model.analyze("A?")["answer_evaluations"] is None
    with pytest.raises(ValueError, match="reviewed answers"):
        model.analyze("A", "B")
    with pytest.raises(ValueError, match="limit"):
        model.analyze("ABC")


def test_split_annotations_train_like_one_joint_observation():
    from dataclasses import replace

    query_part = Example("A?", "ok", "neutral", None, "en", "en", "one")
    tie = Example("B?", "fine", None, (), "en", "en", "two", query_review="tie")
    record = Evaluation(Span("query", 0, 1), None, Span("answer", 0, 2), "positive")
    answer_part = replace(query_part, query_sentiment=None, evaluations=(record,))
    params = dict(epochs=1, hidden_size=8, seed=8)
    actual = train(iter((query_part, answer_part, tie)), **params)
    expected = train([replace(query_part, evaluations=(record,)), tie], **params)
    assert actual.answer_trained and actual.training_groups == {"one", "two"}
    assert "f" in actual.vocabulary  # Answer on the tied query still trains.
    for name, weights in actual.network.state_dict().items():
        assert torch.equal(weights, expected.network.state_dict()[name])
