import json
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from senti_lens.data import Example


def load_comparison():
    path = Path(__file__).resolve().parents[1] / "examples" / "compare_queries.py"
    spec = spec_from_file_location("compare_queries", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QueryPredictor:
    training_groups = {"model-train"}

    def predict_records(self, query):
        return "negative", None


def row(group, sentiment):
    return Example(group, None, sentiment, None, "en", None, group)


def test_majority_uses_training_labels_and_methods_score_same_questions():
    train = [row("source-a", "positive"), row("source-b", "positive")]
    test = [row(str(i), label) for i, label in enumerate(("neutral", "negative", "positive", None))]
    result = load_comparison().compare(train, test, QueryPredictor(), lambda query: "neutral")
    for name, expected in (("majority", "positive"), ("senti_lens", "negative"),
                           ("cardiff_int8", "neutral")):
        assert result[name]["en"]["examples"] == 3
        assert result[name]["en"]["labels"][expected]["predicted"] == 3
    assert result["coverage"]["total"] == {
        "labeled": 3, "scored": 3, "skipped": 0, "skipped_by_reason": {},
    }


@pytest.mark.parametrize("group", ["source", "model-train"])
def test_comparison_rejects_groups_seen_by_either_train_source(group):
    with pytest.raises(ValueError, match="overlap"):
        load_comparison().compare([row("source", "positive")], [row(group, "neutral")], QueryPredictor())


@pytest.mark.parametrize("long_input", [False, True])
def test_limits_apply_to_all_methods_on_identical_originals(long_input):
    module = load_comparison()
    senti_calls, ref_calls = [], []

    class Limited(QueryPredictor):
        max_chars = 4

        def predict_records(self, query, **options):
            senti_calls.append((query, options))
            return "negative", None

    def reference(query):
        ref_calls.append(query)
        if query == "ไทย":
            raise module.ReferenceInputTooLong()
        return "neutral"

    scoring = [row("full", "negative"), row(" full ", "positive"),
               replace(row("ไทย", "neutral"), query_language="th"), row("ignored", None)]
    report = module.compare([row("train", "neutral")], scoring, Limited(), reference,
                            long_input=long_input)
    expected = ["full", " full "] if long_input else ["full"]
    assert senti_calls == [(q, {"long_input": True} if long_input else {}) for q in expected]
    assert ref_calls == expected + ["ไทย"]
    for method in ("majority", "senti_lens", "cardiff_int8"):
        assert report[method]["en"]["examples"] == len(expected)
        assert sum(r["examples"] for r in report[method].values()) == len(expected)
    reasons = {} if long_input else {"senti_lens_char_limit": 1}
    assert report["coverage"]["languages"]["en"] == {
        "labeled": 2, "scored": len(expected), "skipped": 2 - len(expected), "skipped_by_reason": reasons,
    }
    assert report["coverage"]["languages"]["th"] == {
        "labeled": 1, "scored": 0, "skipped": 1, "skipped_by_reason": {"cardiff_token_limit": 1},
    }
    assert report["coverage"]["total"] == {
        "labeled": 3, "scored": len(expected), "skipped": 3 - len(expected),
        "skipped_by_reason": {**reasons, "cardiff_token_limit": 1},
    }


def test_reference_failure_is_visible():
    def broken(query):
        raise ValueError("invalid logits")

    with pytest.raises(ValueError, match="invalid logits"):
        load_comparison().compare([row("train", "neutral")], [row("eligible", "positive")],
                                  QueryPredictor(), broken)


@pytest.mark.parametrize(("positions", "pad", "saved_limit", "expected_limit"),
                         [(7, 1, None, 5), (7, 1, 4, 4), (514, 1, None, 512), (9, 2, 8, 6)])
def test_cardiff_counts_all_tokens_before_inference(tmp_path, monkeypatch, positions, pad,
                                                    saved_limit, expected_limit):
    tokenizers = pytest.importorskip("tokenizers")
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    config = {"model_type": "xlm-roberta", "max_position_embeddings": positions, "pad_token_id": pad,
              "id2label": {"0": "negative", "1": "neutral", "2": "positive"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    eos_id = 2 if pad == 1 else 1
    vocab = {"<s>": 0, "<pad>": pad, "</s>": eos_id, "<unk>": 3, "x": 4}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", eos_id)]
    )
    if saved_limit is not None:
        tokenizer.enable_truncation(saved_limit)
    tokenizer.enable_padding(length=expected_limit + 8, pad_id=pad, pad_token="<pad>")
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    inputs_seen = []

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids")]

        def run(self, outputs, inputs):
            inputs_seen.append(inputs["input_ids"].tolist()[0])
            return [np.array([[0.0, 1.0, 0.0]])]

    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: Session())
    module = load_comparison()
    predict = module.cardiff_predictor(tmp_path)
    assert predict("x " * (expected_limit - 2)) == "neutral"
    with pytest.raises(module.ReferenceInputTooLong, match=f"limit of {expected_limit}"):
        predict("x " * (expected_limit - 1))
    assert inputs_seen == [[0] + [4] * (expected_limit - 2) + [eos_id]]


def test_comparison_uses_each_validated_observation_once():
    merged = row("dev", "neutral")
    complementary = replace(merged, query_sentiment=None, query_holder="self")
    compare = load_comparison().compare
    report = compare([row("train", "positive")], [merged, complementary], QueryPredictor())
    assert report["senti_lens"]["en"]["examples"] == 1
    with pytest.raises(ValueError, match="conflicting query_sentiment"):
        compare([row("train", "positive")], [merged, replace(merged, query_sentiment="negative")],
                QueryPredictor())
