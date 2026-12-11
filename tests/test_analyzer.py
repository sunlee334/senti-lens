import json
from pathlib import Path
import subprocess
import sys

import pytest

from senti_lens import ALGORITHM_VERSION, Analyzer
from senti_lens.cli import main


@pytest.mark.parametrize("blank", [None, "", "  \t\n"])
def test_missing_answer_returns_only_an_unavailable_verdict(blank):
    analyzer = Analyzer()
    verdict = analyzer.predict_answer_verdict("A는 어때요?", blank)
    assert analyzer.analyze("A는 어때요?", blank) == {"answer_verdict": verdict}
    assert (verdict["status"], verdict["reason"], verdict["label"]) == ("unavailable", "missing_answer", None)
    assert verdict["evidence_spans"] == [] and verdict["model_version"] == ALGORITHM_VERSION


def test_default_pair_returns_the_llms_verdict_in_python_and_cli(capsys):
    query = "이 영화는 어때?"
    answer = "보는 내내 슬프고 마음이 무거웠어요. 꼭 추천합니다."
    analyzer = Analyzer()
    result = analyzer.analyze(query, answer)
    assert result["answer_verdict"] == analyzer.predict_answer_verdict(query, answer)
    assert result["answer_verdict"]["label"] == "positive"
    assert any("추천합니다" in span["text"] for span in result["answer_verdict"]["evidence_spans"])
    assert main(["analyze", query, "--answer", answer]) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_only_the_reply_is_scored_even_when_the_question_expresses_an_opinion(capsys):
    analyzer = Analyzer()
    query = "저는 실망했어요. 이 영화는 어때요?"
    for answer, expected in [
        ("꼭 추천합니다.", "positive"),
        ("상영 시간은 100분입니다.", "neutral"),
        ("추천하지 않습니다.", "negative"),
        (None, None),
    ]:
        result = analyzer.analyze(query, answer)
        assert set(result) == {"answer_verdict"}
        assert result["answer_verdict"]["label"] == expected
        argv = ["analyze", query] + (["--answer", answer] if answer else [])
        assert main(argv) == 0
        assert json.loads(capsys.readouterr().out) == result


def test_no_runtime_data_or_external_dependencies(tmp_path):
    # A fresh interpreter with only the package source and the standard library.
    script = r"""
import sys
sys.path.insert(0, sys.argv[1])
from senti_lens import Analyzer
def audit(event, args):
    if event == "open" or event.startswith("socket."):
        raise AssertionError((event, args[0]))
sys.addaudithook(audit)
first = Analyzer().analyze("A는 어떤가요?", "A를 추천합니다.")
second = Analyzer().analyze("A는 어떤가요?", "A를 추천합니다.")
assert first == second and first["answer_verdict"]["label"] == "positive"
assert "torch" not in sys.modules
"""
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-IS", "-c", script, str(src)], cwd=tmp_path, check=True)


def test_prior_calls_do_not_change_the_verdict():
    analyzer = Analyzer()
    before = analyzer.analyze("그건 어때?", "추천하기 어려워요.")
    analyzer.analyze("기뻐요! A가 어떤가요?", "A는 제가 추천합니다.")
    assert analyzer.analyze("그건 어때?", "추천하기 어려워요.") == before


@pytest.mark.parametrize("max_chars", [0, -1, True, 1.2])
def test_invalid_limits(max_chars):
    with pytest.raises(ValueError, match="max_chars"):
        Analyzer(max_chars=max_chars)


def test_cli_python_parity_and_character_limit(capsys):
    q, a = "B는 어떤가요?", "A는 권하지 않습니다. B를 추천합니다."
    analyzer = Analyzer(max_chars=10)
    short = analyzer.predict_answer_verdict(q, a)
    assert (short["status"], short["reason"], short["label"]) == ("failed", "input_too_long", None)
    assert short["input_chars"] == len(q) + len(a)
    assert main(["analyze", q, "--answer", a, "--max-chars", "10", "--long-input"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == analyzer.analyze(q, a, long_input=True)
    assert result["answer_verdict"]["long_input_used"] is True


def test_out_of_memory_yields_a_failed_verdict(monkeypatch):
    def out_of_memory(*args):
        raise MemoryError()

    monkeypatch.setattr("senti_lens.analyzer.interpret", out_of_memory)
    result = Analyzer().predict_answer_verdict("How is A?", "Great.")
    assert (result["status"], result["reason"], result["label"]) == ("failed", "out_of_memory", None)
    assert result["evidence_spans"] == []
