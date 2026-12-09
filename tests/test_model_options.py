import json

import pytest
import torch

from senti_lens import Analyzer
from senti_lens.cli import main
from senti_lens.data import LABELS, Evaluation, Span
from senti_lens.model import Network, _contrastive_pairs, hangul_jamo_ids


@pytest.fixture(autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            yield
    finally:
        torch.set_num_threads(threads)


def test_corruptions_change_one_role_and_exclude_every_gold_link():
    targets = [Span("query", i, i + 1) for i in range(32)]
    evidence = [Span("answer", i, i + 1) for i in range(32)]
    gold = {(t, None, e) for t in targets for e in evidence}
    gold.add((None, None, evidence[0]))
    pairs = _contrastive_pairs(gold, [targets, targets, evidence], limit=12)
    assert len(pairs) <= 3 * len(gold)
    assert len(pairs) == len(set(pairs))
    assert all(pos in gold and neg not in gold for pos, neg in pairs)
    assert all(sum(x != y for x, y in zip(pos, neg)) == 1 for pos, neg in pairs)
    # Every other target for the first evidence is already correct, including null.
    assert ((targets[0], None, evidence[0]), (targets[0], targets[0], evidence[0])) in pairs
    assert ((targets[1], None, evidence[1]), (None, None, evidence[1])) in pairs


def test_contrastive_loss_changes_connection_weights_with_identical_candidates():
    # All spans fit inside the existing proposal product. Only the pairwise
    # training objective can explain a difference in the two gradients.
    net = Network(4, 8)
    query, answer = torch.tensor([2]), torch.tensor([3])
    gold = (Evaluation(Span("query", 0, 1), None, Span("answer", 0, 1), "positive"),)
    baseline = net.loss(query, answer, None, gold)
    net.contrastive_links = True
    extra = net.loss(query, answer, None, gold) - baseline
    assert extra.item() > 0
    extra.backward()
    head = net.relations[-1]
    assert head.weight.grad[0].abs().sum() > 0
    # Adding the same constant to both logits cannot change their ranking.
    assert head.bias.grad[0].item() == pytest.approx(0.0, abs=1e-6)


def test_dropout_trains_unknown_and_preserves_whitespace_and_input():
    net = Network(6, 8, char_dropout=1.0)
    query = torch.tensor([2, 1, 3, 4, 5])
    net.loss(query, torch.empty(0, dtype=torch.long), 0, None).backward()
    gradient = net.embedding.weight.grad
    assert gradient[0].abs().sum() > 0
    assert gradient[1].abs().sum() > 0
    assert gradient[2:].count_nonzero() == 0
    assert query.tolist() == [2, 1, 3, 4, 5]
    with pytest.raises(ValueError, match="char_dropout"):
        Network(6, 8, char_dropout=float("nan"))


def test_jamo_features_match_all_modern_syllables_in_original_positions():
    # Independent Unicode Hangul decomposition arithmetic checks the NFD mapping.
    for offset in range(11172):
        onset, remainder = divmod(offset, 21 * 28)
        vowel, coda = divmod(remainder, 28)
        assert hangul_jamo_ids(chr(0xAC00 + offset)) == (
            onset + 1, vowel + 20, coda + 40 if coda else 0,
        )
    model = Analyzer(Network(3, 8, hangul_jamo=True), {"가": 2}, hidden_size=8,
                     max_chars=16, training_groups=[], answer_trained=True)
    text = " 가각😀가\u0301\t"
    rows = model._encode(text)
    assert rows.shape == (len(text), 4)
    assert rows.tolist() == [
        [1, 0, 0, 0], [2, 1, 20, 0], [0, 1, 20, 41], [0, 0, 0, 0],
        [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0],
    ]
    assert model._encode(None).shape == (0, 4)


def test_cli_train_and_reload_with_unseen_hangul_and_seeded_dropout(tmp_path, capsys):
    data = tmp_path / "train.jsonl"
    record = {
        "target": {"source": "query", "start": 0, "end": 1}, "aspect": None,
        "evidence": {"source": "answer", "start": 0, "end": 1}, "sentiment": "positive",
    }
    data.write_text(json.dumps({
        "group_id": "one", "query_language": "ko", "answer_language": "ko",
        "query": "차?", "query_sentiment": "neutral", "answer": "참",
        "answer_evaluations": [record],
    }), encoding="utf8")
    path = tmp_path / "model.pt"
    argv = ["train", str(data), str(path), "--epochs", "25", "--hidden-size", "12",
            "--learning-rate", "0.015", "--seed", "17", "--contrastive-links",
            "--char-dropout", "0.3", "--hangul-jamo"]
    assert main(argv) == 0
    first = Analyzer.load(path)
    assert "찬" not in first.vocabulary
    assert first.network.contrastive_links and first.network.hangul_jamo
    assert first.network.char_dropout == 0.3
    assert main(["analyze", str(path), "차?", "--answer", "찬", "--spans"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "query_sentiment": "neutral", "answer_evaluations": [{
            "target": "차", "aspect": None, "evidence": "찬", "sentiment": "positive",
            "spans": {key: record[key] for key in ("target", "aspect", "evidence")},
        }],
    }
    assert main(argv) == 0
    repeated = Analyzer.load(path).network.state_dict()
    for key, weight in first.network.state_dict().items():
        assert torch.equal(weight, repeated[key])


def test_loads_legacy_v1_weights_without_feature_fields(tmp_path):
    net = Network(4, 8)
    query, answer = "가?", "나"
    link = (Span("query", 0, 1), None, Span("answer", 0, 1))
    expected_label, expected_rows = net.predict(torch.tensor([2, 3]), torch.tensor([0]),
                                               gold_links=(link,))
    path = tmp_path / "v1.pt"
    torch.save({"format": 1, "vocabulary": {"가": 2, "?": 3}, "hidden_size": 8,
                "max_chars": 10, "training_groups": [], "answer_trained": True,
                "labels": list(LABELS), "weights": net.state_dict()}, path)
    loaded = Analyzer.load(path)
    assert loaded.predict_records(query, answer, gold_links=(link,)) == (
        LABELS[expected_label], expected_rows,
    )
