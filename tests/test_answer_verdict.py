import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from senti_lens import Analyzer, VerdictAnnotation, evaluate, load_jsonl, train
from senti_lens.cli import main
from senti_lens.data import LABELS, Evaluation, Example, Span
from senti_lens.model import Network
from senti_lens.verdict import LEGACY_MODEL_FAMILY, verdict_inputs


def row(query, answer, label, *, group="train", status="classified", evidence=(), observation=None):
    return Example(query, answer, None, None, "ko", "ko" if answer and answer.strip() else None, group,
                   answer_verdict=VerdictAnnotation(status, label, evidence), observation_id=observation)


@pytest.fixture(scope="module")
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    answer = "A는 좁은 방에 권하지 않습니다. B는 좁은 방에 추천합니다."
    split = answer.index("B")
    try:
        yield train([
            row("A는 좁은 방에 적합합니까?", answer, "negative", evidence=(Span("answer", 0, split - 1),)),
            row("B는 좁은 방에 적합합니까?", answer, "positive", evidence=(Span("answer", split, len(answer)),)),
            row("무게가 얼마입니까?", "제품 무게는 1kg입니다.", "neutral"),
            row("그 모델은 어때요?", "어떤 모델인지 알려주시겠어요?", None, status="needs_review"),
            Example("검수 전", "🐢" * 100, None, None, "ko", "ko", "unreviewed"),
            row("답변 누락", None, None, status="unavailable", group="missing"),
        ], epochs=45, hidden_size=16, learning_rate=0.008, max_chars=80)
    finally:
        torch.set_num_threads(threads)


def test_verdict_only_checkpoint_learns_the_question_target_and_roundtrips(model, tmp_path):
    assert not model.query_trained and not model.answer_trained
    assert model.training_groups == {"train"}
    assert "🐢" not in model.vocabulary
    answer = "A는 좁은 방에 권하지 않습니다. B는 좁은 방에 추천합니다."
    path = tmp_path / "verdict.pt"
    model.save(path)
    restored = Analyzer.load(path)
    assert restored.verdict_model_version == model.verdict_model_version
    assert restored.training_query_fingerprints == model.training_query_fingerprints
    verdicts = []
    for target, expected in ("A", "negative"), ("B", "positive"):
        query = f"{target}는 좁은 방에 적합합니까?"
        prediction = restored.analyze(query, answer, include_answer_verdict=True)
        assert prediction["query_sentiment"] is None and prediction["answer_evaluations"] is None
        verdict = prediction["answer_verdict"]
        assert verdict["status"] == "classified" and verdict["label"] == expected
        assert verdict == model.predict_answer_verdict(query, answer)
        assert verdict["evidence_spans"][0]["text"].startswith(target)
        verdicts.append(verdict)
    assert verdicts[0]["model_version"] == verdicts[1]["model_version"]
    assert restored.predict_answer_verdict("그 모델은 어때요?", "어떤 모델인지 알려주시겠어요?")["status"] == "needs_review"


def test_unseen_targets_with_opposite_judgments_in_one_sentence():
    first = "A는 좁은 방에 권하지 않지만 B는 좁은 방에 추천합니다."
    second = "B는 책상에서 사용하기에 좋지만 A는 책상에서는 권하지 않습니다."
    model = train([
        row("A는 좁은 방에 적합합니까?", first, "negative"),
        row("B는 좁은 방에 적합합니까?", first, "positive"),
        row("B는 책상에서 사용하기에 좋습니까?", second, "positive"),
        row("A는 책상에서 사용하기에 좋습니까?", second, "negative"),
    ], epochs=70, hidden_size=16, learning_rate=0.009)
    assert "C" not in model.vocabulary and "D" not in model.vocabulary
    for answer, purpose in ((first, "좁은 방에 적합합니까?"), (second, "책상에서 사용하기에 좋습니까?")):
        for written, queried in (("C D", "C D"), ("C D", "c d"), ("Ｃ Ｄ", "C D"),
                                 ("c d", "Ｃ Ｄ"), ("ZX-7 ZX-9", "zx-7 ＺＸ－９")):
            left, right = written.split()
            original = answer.replace("A", left).replace("B", right)
            predictions = [model.predict_answer_verdict(f"{target}는 {purpose}", original)
                           for target in queried.split()]
            assert [prediction["label"] for prediction in predictions] == ["negative", "positive"], (written, queried)
            assert all(original[span["start"]:span["end"]] == span["text"]
                       for prediction in predictions for span in prediction["evidence_spans"])


@pytest.mark.parametrize("hangul_jamo", [False, True])
def test_legacy_checkpoint_has_same_default_and_reports_unsupported(hangul_jamo, tmp_path, capsys):
    legacy = train([replace(row("Q?", None, None, status="unavailable"),
                            answer_verdict=None, query_sentiment="neutral")],
                   epochs=1, hidden_size=8, hangul_jamo=hangul_jamo)
    path = tmp_path / "legacy.pt"
    legacy.save(path)
    assert torch.load(path, weights_only=True)["format"] == (2 if hangul_jamo else 1)
    loaded = Analyzer.load(path)
    default = loaded.analyze("Q?")
    assert default == legacy.analyze("Q?") and set(default) == {"query_sentiment", "answer_evaluations"}
    with pytest.raises(ValueError, match="reviewed answers"):
        loaded.analyze("Q?", "yes")
    assert main(["analyze", str(path), "Q?", "--answer", "yes", "--answer-verdict"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["query_sentiment"] == default["query_sentiment"]
    assert output["answer_evaluations"] is None
    verdict = output["answer_verdict"]
    assert verdict["status"] == "unsupported"
    assert verdict["label"] is None and verdict["model_version"] is None
    report = evaluate(loaded, [row("다른 질문", "응답", "negative", group="heldout")])["answer_verdict"]
    assert report["supported"] is False and report["status_counts"] == {"unsupported": 1}


def test_multitask_checkpoint_keeps_both_other_outputs(tmp_path):
    joint = replace(row("Q?", "추천합니다.", "positive"),
                    query_sentiment="neutral", evaluations=())
    model = train([joint], epochs=1, hidden_size=8)
    path = tmp_path / "joint.pt"
    model.save(path)
    loaded = Analyzer.load(path)
    assert loaded.query_trained and loaded.answer_trained and loaded.verdict_model_version
    result = loaded.analyze(joint.query, joint.answer, include_answer_verdict=True)
    assert result.pop("answer_verdict") == loaded.predict_answer_verdict(joint.query, joint.answer)
    assert result == loaded.analyze(joint.query, joint.answer)


def test_verdict_calibration_persists_threshold_and_keeps_validation_groups_held_out(tmp_path, monkeypatch):
    training = [row("학습 질문", "알맞습니다.", "positive")]
    validation = [
        row("절차는 어떻게 되나요?", "절차 설명", "neutral", group="calibration"),
        row("이 방법이 적합해요?", "추천", "positive", group="calibration"),
        row("이 모델이 적합해요?", "비추천", "negative", group="calibration"),
        row("대상은 무엇인가요?", "모델을 알려주세요.", None, group="calibration", status="needs_review"),
    ]
    scores = iter((torch.tensor([-2.0, 3.0, -2.0, -2.0]), torch.tensor([-2.0, -2.0, 3.0, -2.0]),
                   torch.tensor([3.0, -2.0, -2.0, -2.0]), torch.tensor([-0.1, -0.1, 1.1, 0.0])))
    monkeypatch.setattr(Network, "predict_verdict", lambda *args: (next(scores), torch.zeros(1)))
    model = train(training, epochs=1, hidden_size=8, verdict_validation=validation)
    assert model.verdict_threshold > 0.5
    path = tmp_path / "calibrated.pt"
    model.save(path)
    loaded = Analyzer.load(path)
    assert loaded.verdict_threshold == model.verdict_threshold
    assert loaded.verdict_model_version == model.verdict_model_version
    with pytest.raises(ValueError, match="calibration"):
        evaluate(loaded, validation)
    with pytest.raises(ValueError, match="Normalized evaluation queries"):
        evaluate(loaded, [replace(validation[0], group_id="renamed")])
    monkeypatch.setattr(Network, "predict_verdict", lambda *args: (
        torch.tensor([-0.1, -0.1, 1.1, 0.0]), torch.zeros(1),
    ))
    inference = loaded.predict_answer_verdict("평가 질문", "다른 답변입니다.")
    assert (inference["status"], inference["reason"]) == ("needs_review", "low_confidence")


def test_verdict_calibration_rejects_training_overlap_and_requires_all_three_labels():
    training = [row("학습 질문", "알맞습니다.", "positive")]
    overlap = [replace(training[0], group_id="renamed")]
    with pytest.raises(ValueError, match="also appear in training"):
        train(training, epochs=1, hidden_size=8, verdict_validation=overlap)
    incomplete = [row("새 질문", "사용법입니다.", "neutral", group="calibration")]
    with pytest.raises(ValueError, match="all three"):
        train(training, epochs=1, hidden_size=8, verdict_validation=incomplete)


def test_v1_verdict_checkpoint_still_loads(tmp_path):
    net = Network(2, 8, verdict_family=LEGACY_MODEL_FAMILY)
    path = tmp_path / "v1.pt"
    version = f"{LEGACY_MODEL_FAMILY}:{'a' * 64}"
    torch.save({
        "format": 3, "labels": list(LABELS), "vocabulary": {}, "hidden_size": 8, "max_chars": 100,
        "weights": net.state_dict(), "training_groups": [], "training_query_fingerprints": [],
        "answer_trained": False, "query_trained": False, "verdict_model_version": version,
    }, path)
    result = Analyzer.load(path).predict_answer_verdict("어때요?", "추천합니다.")
    assert result["model_version"] == version
    assert result["status"] in ("classified", "needs_review")


def test_joint_evaluation_reports_overlong_verdict_without_losing_query():
    joint = replace(row("학습 질문", "추천합니다.", "positive"), query_sentiment="neutral", evaluations=())
    model = train([joint], epochs=1, hidden_size=8, max_chars=25)
    heldout = replace(joint, query="다른 질문", answer="책상용으로 추천합니다. " * 5, group_id="eval")
    result = evaluate(model, [heldout])
    assert result["answer_verdict"]["reason_counts"] == {"input_too_long": 1}
    assert result["languages"]["ko"]["query"]["examples"] == 1
    assert result["languages"]["ko"]["answer"]["inference"]["all"]["samples"] == 0
    assert result["length_failures"] == {"query": {}, "answer": {"ko": 1}}
    long_result = evaluate(model, [heldout], long_input=True)
    assert long_result["answer_verdict"]["long_input_used"] == 1
    assert long_result["languages"]["ko"]["answer"]["inference"]["all"]["samples"] == 1
    assert "length_failures" not in long_result


@pytest.mark.parametrize("stage", ["prediction", "proposals", "diagnostic"])
def test_joint_evaluation_continues_after_legacy_memory_failure(monkeypatch, stage):
    joint = replace(row("학습 질문", "추천합니다.", "positive"), query_sentiment="neutral", evaluations=())
    model = train([joint], epochs=1, hidden_size=8, max_chars=25)
    long = replace(joint, query="장문 질문", answer="책상용으로 추천합니다. " * 5, group_id="long",
                   evaluations=(Evaluation(None, None, Span("answer", 0, 12), "positive"),))
    short = replace(joint, query="짧은 질문", group_id="short")
    net = model.network
    predict, propose = net.predict, net.proposal_spans

    def fail_predict(query_ids, answer_ids, **kwargs):
        if len(answer_ids) > model.max_chars and (stage == "prediction" or (
            stage == "diagnostic" and kwargs.get("gold_links") is not None
        )):
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return predict(query_ids, answer_ids, **kwargs)

    def fail_propose(query_ids, answer_ids, **kwargs):
        if stage == "proposals" and len(answer_ids) > model.max_chars:
            raise torch.OutOfMemoryError("test")
        return propose(query_ids, answer_ids, **kwargs)

    monkeypatch.setattr(net, "predict", fail_predict)
    monkeypatch.setattr(net, "proposal_spans", fail_propose)
    report = evaluate(model, [long, short], long_input=True)
    assert report["answer_verdict"]["reviewed_answers"] == 2
    assert report["answer_verdict"]["long_input_used"] == 1
    assert report["memory_failures"] == {"query": {}, "answer": {"ko": 1}}
    assert report["languages"]["ko"]["query"]["examples"] == 2
    assert all(mode["all"]["samples"] == 1 for mode in report["languages"]["ko"]["answer"].values())
    assert report["languages"]["ko"]["proposal_recall"]["evidence"]["gold"] == 0


@pytest.mark.parametrize("before", [0, 10, 20])
def test_long_input_limit_and_original_offsets_via_cli(model, monkeypatch, capsys, before):
    condition = "🧪 조용한 곳이라면 방해되지 않으므로 써도 좋습니다."
    filler = "  전원 버튼을 눌러 주세요. "
    answer = filler * before + "  " + condition + "  " + filler * (20 - before)
    query = "조용한 방에서 어떻게 쓰나요?"
    engine = model.network

    def score(query_ids, answer_ids, inputs):
        assert len(query_ids) == len(query) and len(answer_ids) == len(answer)
        scores = torch.full((len(inputs.spans),), -10.0)
        scores[before] = 10.0
        return torch.tensor([-5.0, -5.0, 5.0, -5.0]), scores

    monkeypatch.setattr(engine, "predict_verdict", score)
    monkeypatch.setattr(Analyzer, "load", lambda path: model)
    assert main(["analyze", "verdict.pt", query, "--answer", answer, "--answer-verdict"]) == 0
    result = json.loads(capsys.readouterr().out)["answer_verdict"]
    assert result["status"] == "failed" and result["reason"] == "input_too_long"
    assert not result["long_input_used"] and result["input_chars"] == len(query + answer)
    assert main(["analyze", "verdict.pt", query, "--answer", answer, "--answer-verdict-only", "--long-input"]) == 0
    verdict = json.loads(capsys.readouterr().out)["answer_verdict"]
    assert verdict["long_input_used"] and verdict["label"] == "positive"
    assert len(verdict["evidence_spans"]) == 1
    span = verdict["evidence_spans"][0]
    assert span["source"] == "answer" and span["text"] == answer[span["start"]:span["end"]]
    assert span["text"] == condition
    for missing in (None, "", " \u3000\t"):
        verdict = model.predict_answer_verdict(query, missing)
        assert verdict["status"] == "unavailable" and verdict["label"] is None
        assert verdict["evidence_spans"] == []


@pytest.mark.parametrize("error", [
    torch.OutOfMemoryError("test"),
    RuntimeError("[enforce fail at alloc_cpu.cpp:135] DefaultCPUAllocator: can't allocate memory"),
])
def test_failed_long_processing_is_distinct_from_review_and_missing(model, monkeypatch, error):
    def out_of_memory(*args):
        raise error

    monkeypatch.setattr(model.network, "predict_verdict", out_of_memory)
    result = model.predict_answer_verdict("다른 질문", "응답" * 100, long_input=True)
    assert (result["status"], result["label"], result["reason"]) == ("failed", None, "out_of_memory")
    assert result["long_input_used"]


def test_combined_analysis_returns_verdict_if_opinion_extraction_runs_out_of_memory(monkeypatch):
    joint = replace(row("학습 질문", "적합합니다.", "positive"), query_sentiment="neutral", evaluations=())
    model = train([joint], epochs=1, hidden_size=8, max_chars=25)

    def fail(*args, **options):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

    monkeypatch.setattr(model.network, "predict", fail)
    query, answer = "다른 질문", "응답" * 50
    verdict = model.predict_answer_verdict(query, answer, long_input=True)
    result = model.analyze(query, answer, include_answer_verdict=True, long_input=True)
    assert result["answer_verdict"] == verdict
    assert result["query_sentiment"] is None and result["answer_evaluations"] is None
    assert result["analysis_failures"] == {"query_sentiment": "out_of_memory", "answer_evaluations": "out_of_memory"}


def test_verdict_propagates_nonallocation_runtime_errors(model, monkeypatch):
    def fail(*args):
        raise RuntimeError("unexpected tensor shape")

    monkeypatch.setattr(model.network, "predict_verdict", fail)
    with pytest.raises(RuntimeError, match="unexpected tensor shape"):
        model.predict_answer_verdict("다른 질문", "응답" * 100, long_input=True)


@pytest.mark.parametrize("restriction_first", [True, False])
def test_verdict_evidence_preserves_neighboring_restriction(model, monkeypatch, restriction_first):
    def score(query_ids, answer_ids, inputs):
        assert len(inputs.spans) == 2
        attention = [-10.0, 10.0] if restriction_first else [10.0, -10.0]
        return torch.tensor([-5.0, -5.0, 5.0, -5.0]), torch.tensor(attention)

    monkeypatch.setattr(model.network, "predict_verdict", score)
    sentences = ["🔇 다음 평가는 음소거한 경우에만 해당됩니다.", "조용한 장소에서 추천합니다."]
    answer = "  " + "\n\n".join(sentences if restriction_first else reversed(sentences)) + "  "
    result = model.predict_answer_verdict("이 스피커를 조용한 곳에서 쓰려는데 적합한가요?", answer, long_input=True)
    assert result["label"] == "positive"
    spans = result["evidence_spans"]
    assert all(answer[span["start"]:span["end"]] == span["text"] for span in spans)
    assert "음소거한 경우에만" in " ".join(span["text"] for span in spans)
    assert "조용한 장소에서 추천합니다." in " ".join(span["text"] for span in spans)


def test_numbered_procedure_keeps_the_same_verdict_scores_and_original_evidence(model):
    query = "필터는 어떻게 교체하나요?"
    plain = "전원을 끄세요. 덮개를 여세요. 새 필터를 끼우세요."
    numbered = "1. 전원을 끄세요. 2. 덮개를 여세요. 3. 새 필터를 끼우세요."
    scores = []
    for answer in (plain, numbered):
        inputs = verdict_inputs(query, answer)
        assert [answer[span.start:span.end] for span in inputs.spans] == [
            "전원을 끄세요.", "덮개를 여세요.", "새 필터를 끼우세요.",
        ]
        scores.append(model.network.predict_verdict(model._encode(query), model._encode(answer), inputs))
    assert all(torch.equal(left, right) for left, right in zip(*scores))


def test_verdict_does_not_attach_a_restriction_for_a_different_target(model, monkeypatch):
    answer = "A는 야외에서만 추천합니다. B는 실내에도 추천합니다."
    monkeypatch.setattr(model.network, "predict_verdict", lambda *args: (
        torch.tensor([-5.0, -5.0, 5.0, -5.0]), torch.tensor([-10.0, 10.0]),
    ))
    result = model.predict_answer_verdict("B는 실내에 적합한가요?", answer)
    assert [span["text"] for span in result["evidence_spans"]] == ["B는 실내에도 추천합니다."]


def test_verdict_evaluation_scores_reviewed_evidence_with_union_of_overlapping_spans(model, monkeypatch):
    first = row("절차를 알려주세요.", "열고 닫아 주세요.", "neutral", group="evidence", evidence=(
        Span("answer", 0, 5), Span("answer", 3, 8),
    ))
    unannotated = row("방법이 뭐예요?", "준비 후 사용합니다.", "neutral", group="unannotated")

    def predict(query, answer, **kwargs):
        return {"status": "classified", "label": "neutral", "reason": "model_prediction", "long_input_used": False,
                "evidence_spans": [{"source": "answer", "start": 1, "end": 6, "text": answer[1:6]}]}

    monkeypatch.setattr(model, "predict_answer_verdict", predict)
    report = evaluate(model, [first, unannotated])["answer_verdict"]["evidence"]
    assert report["samples"] == 1
    assert report["exact_answers"] == 0
    assert report["character_overlap"]["precision"] == 1.0
    assert report["character_overlap"]["recall"] == pytest.approx(5 / 8)


def test_verdict_input_groups_and_masking(model):
    heldout = row("별개 쿼리", "응답", "negative", group="heldout")
    with pytest.raises(ValueError, match="also appear in training"):
        evaluate(model, [replace(heldout, group_id="train")])
    with pytest.raises(ValueError, match="Normalized evaluation queries"):
        evaluate(model, [replace(heldout, query="  Ａ는  좁은 방에 적합합니까？ ")])


def test_review_metrics_use_only_reviewed_rows_and_separate_denominators(model, monkeypatch):
    query = "평가용 질문"
    rows = [
        row(query, "응답", "positive", group="heldout", observation="one"),
        row(query, "응답", "positive", group="heldout", observation="two"),
        row(query, "판단", "negative", group="heldout", observation="three"),
        row(query, "다른 판단", "neutral", group="heldout", observation="four"),
        row(query, "문맥이 부족한 답변", None, status="needs_review", group="heldout", observation="five"),
        row(query, None, None, status="unavailable", group="heldout", observation="six"),
        replace(row(query, "미검수", "neutral", group="heldout", observation="seven"), answer_verdict=None),
    ]
    outputs = {
        "응답": ("classified", "negative"), "판단": ("needs_review", None),
        "다른 판단": ("classified", "neutral"), "문맥이 부족한 답변": ("needs_review", None),
        None: ("unavailable", None),
    }

    def infer(query, answer, *, long_input):
        status, label = outputs[answer]
        return {"status": status, "label": label, "reason": status, "long_input_used": False}

    monkeypatch.setattr(model, "predict_answer_verdict", infer)
    report = evaluate(model, rows)["answer_verdict"]
    assert report["macro_f1"] == pytest.approx(1 / 3)
    assert report["labels"]["neutral"]["precision"] == report["labels"]["neutral"]["recall"] == 1
    assert report["polarity_reversals"] == {"positive_to_negative": 2, "negative_to_positive": 0, "total": 2}
    assert report["abstention_rate"] == pytest.approx(2 / 5)
    group = report["groups"]["heldout"]
    assert [group[key] for key in ("total_observations", "total_answers", "reviewed_answers",
                                   "classified", "gold_classified")] == [7, 6, 5, 3, 4]
    assert group["label_proportions"]["positive"] == {
        "predicted_ratio": 0, "gold_ratio": 0.5, "difference_pp": -50,
    }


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


def test_spanning_gold_evidence_supervises_multiple_sentence_units():
    answer = " 🚫 거친 길에는 추천하지 않습니다. 대신 포장도로에서 사용하세요."
    end_of_condition = answer.index("사용하세요.")
    inputs = verdict_inputs("거친 길에서는 어떤가요?", answer, (Span("answer", 1, end_of_condition),))
    assert len(inputs.spans) == 2 and inputs.evidence.sum().item() == pytest.approx(1)
    assert all(inputs.evidence > 0)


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
