import json

import pytest
import torch

from senti_lens import Analyzer, evaluate
from senti_lens.cli import main
from senti_lens.data import Evaluation, Example, Span
from senti_lens.model import Network, SPAN_ROLES


def models(query, answer, limit, *, jamo=False):
    vocabulary = {ch: i for i, ch in enumerate(sorted(set(query + answer)), 2)}
    with torch.random.fork_rng():
        torch.manual_seed(57)
        net = Network(len(vocabulary) + 2, 8, hangul_jamo=jamo)
    attrs = dict(hidden_size=8, training_groups=(), answer_trained=True)
    return (Analyzer(net, vocabulary, max_chars=limit, **attrs),
            Analyzer(net, vocabulary, max_chars=len(query + answer), **attrs))


@pytest.mark.parametrize("jamo", (False, True))
def test_long_proposals_records_and_all_diagnostics_match_dense(jamo, monkeypatch):
    query, answer = "묻는 쪽🙂", "قرأت ดี  좋음"
    tiled, dense = models(query, answer, 4, jamo=jamo)
    # Every candidate passes. Preserve independent span scores for ranking.
    with torch.no_grad():
        dense.network.width_bias.weight.fill_(3)
        dense.network.relations[-1].weight[0].zero_()
        dense.network.relations[-1].bias[0] = 1

    proposals = dense.proposal_spans(query, answer)
    expected = dense.analyze(query, answer, include_spans=True)
    assert expected["answer_evaluations"]
    gold = Evaluation(Span("query", 0, 2), None, Span("answer", 4, 11), "positive")
    example = Example(query, answer, "neutral", (gold,), "ko", "mixed", "test")
    expected_report = evaluate(dense, [example])

    shapes = []
    score_tile = tiled.network._score_tile

    def bounded_tile(*args):
        tile = score_tile(*args)
        shapes.append(tile.shape[-2:])
        assert max(tile.shape[-2:]) <= tiled.max_chars
        return tile

    monkeypatch.setattr(tiled.network, "_score_tile", bounded_tile)
    assert tiled.proposal_spans(query, answer, long_input=True) == proposals
    assert tiled.analyze(query, answer, include_spans=True, long_input=True) == expected
    assert evaluate(tiled, [example], long_input=True) == expected_report
    assert (4, 4) in shapes
    with pytest.raises(ValueError, match="limit"):
        tiled.analyze(query, answer)
    with pytest.raises(ValueError, match="limit"):
        evaluate(tiled, [example])


def test_tied_lengths_use_global_offsets_through_last_rectangular_tile():
    query, answer = " A", "  ก🙂ب가xyب"
    tiled, dense = models(query, answer, 3)
    net = tiled.network
    with torch.no_grad():
        # All valid spans tie within a role. Force evidence long enough to span tiles.
        for layer in (net.start, net.end, net.boundaries):
            layer.weight.zero_()
            layer.bias.zero_()
        net.width_bias.weight.zero_()
        net.width_bias.weight[:, 2].fill_(-1.)
        net.width_bias.weight[3, 2] = 1.
        net.relations[-1].weight[0].zero_()
        net.relations[-1].bias[0] = 1.

    def ranked_spans(role):
        candidates = []
        for source, text in (("query", query), ("answer", answer)):
            if role == "evidence" and source == "query":
                continue
            for start in range(len(text)):
                for end in range(start + 1, len(text) + 1):
                    if text[start:end].strip():
                        score = 0 if role != "evidence" else (1 if end - start >= 8 else -1)
                        candidates.append((score, Span(source, start, end)))
        # Stable sort preserves source, start, end order on ties.
        return sorted(candidates, key=lambda item: -item[0])[:net.proposal_limit]

    proposals = tiled.proposal_spans(query, answer, long_input=True)
    for role in SPAN_ROLES:
        ordered = ranked_spans(role)
        assert proposals[role].top_k == tuple(span for _, span in ordered)
        assert proposals[role].accepted == tuple(span for value, span in ordered if value > 0)

    records = tiled.analyze(query, answer, include_spans=True, long_input=True)["answer_evaluations"]
    assert [r["evidence"] for r in records] == [answer[:8], answer, answer[1:]]
    assert all(r["target"] is None and r["aspect"] is None for r in records)
    assert records[-1]["spans"]["evidence"] == {"source": "answer", "start": 1, "end": 9}
    assert dense.proposal_spans(query, answer) == dense.proposal_spans(query, answer, long_input=True)


def test_query_only_and_cli_long_input(tmp_path, capsys):
    query, answer = "받은 질문", "Good!"
    tiled, dense = models(query, answer, 2)
    assert tiled.analyze(query, "  ", long_input=True) == dense.analyze(query)
    tiled.answer_trained = False
    assert tiled.analyze(query, long_input=True) == dense.analyze(query)
    with pytest.raises(ValueError, match="reviewed answers"):
        tiled.analyze(query, answer, long_input=True)
    tiled.answer_trained = True
    checkpoint = tmp_path / "sentiment.pt"
    tiled.save(checkpoint)
    assert main(["analyze", str(checkpoint), query, "--answer", answer, "--spans", "--long-input"]) == 0
    assert json.loads(capsys.readouterr().out) == tiled.analyze(query, answer, include_spans=True,
                                                               long_input=True)
    data = tmp_path / "heldout.jsonl"
    data.write_text(json.dumps(dict(group_id="heldout", query_language="ko", query=query,
                                    query_sentiment="neutral", answer_language="en",
                                    answer=answer, answer_evaluations=[])) + "\n")
    assert main(["evaluate", str(checkpoint), str(data), "--long-input"]) == 0
    scores = json.loads(capsys.readouterr().out)["languages"]
    assert scores["ko"]["query"]["examples"] == 1
    assert scores["en"]["answer"]["inference"]["all"]["samples"] == 1
