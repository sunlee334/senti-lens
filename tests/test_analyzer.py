import json
from pathlib import Path
import subprocess
import sys

import pytest

from senti_lens import ALGORITHM_VERSION, Analyzer
from senti_lens.cli import main


@pytest.mark.parametrize("blank", [None, "", "  \t\n"])
def test_missing_answer_preserves_legacy_two_field_shape(blank):
    analyzer = Analyzer()
    assert analyzer.analyze("A는 어때요?", blank) == {"query_sentiment": "neutral", "answer_evaluations": None}
    verdict = analyzer.predict_answer_verdict("A는 어때요?", blank)
    assert (verdict["status"], verdict["reason"], verdict["label"]) == ("unavailable", "missing_answer", None)
    assert verdict["evidence_spans"] == [] and verdict["model_version"] == ALGORITHM_VERSION


def test_no_runtime_data_or_external_dependencies(tmp_path):
    # A fresh interpreter with only the package source and the standard library.
    script = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from senti_lens import Analyzer
def audit(event, args):
    if event == "open" or event.startswith("socket."):
        raise AssertionError((event, args[0]))
sys.addaudithook(audit)
first = Analyzer().analyze("A는 어떤가요?", "A를 추천합니다.", include_answer_verdict=True)
second = Analyzer().analyze("A는 어떤가요?", "A를 추천합니다.", include_answer_verdict=True)
assert first == second and first["answer_verdict"]["label"] == "positive"
assert "torch" not in sys.modules
"""
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-IS", "-c", script, str(src)], cwd=tmp_path, check=True)


def test_query_sentiment_is_independent_and_instances_keep_no_history():
    analyzer = Analyzer()
    before = analyzer.analyze("그건 어때?", "추천하기 어려워요.", include_answer_verdict=True)
    analyzer.analyze("기뻐요! A가 어떤가요?", "A는 제가 추천합니다.")
    assert analyzer.analyze("그건 어때?", "추천하기 어려워요.", include_answer_verdict=True) == before
    assert before["answer_evaluations"][0]["target"] is None
    assert before["query_sentiment"] == analyzer.analyze("그건 어때?")["query_sentiment"]


def test_old_checkpoint_rejected_without_opening_path(tmp_path, capsys):
    path = tmp_path / "never-opened.pt"
    with pytest.raises(ValueError, match=r"Analyzer\(\)"):
        Analyzer.load(path)
    for args in (["train", "data", str(path)], ["analyze", str(path), "Old query"]):
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2
    assert "does not accept a checkpoint" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize("max_chars", [0, -1, True, 1.2])
def test_invalid_limits(max_chars):
    with pytest.raises(ValueError, match="max_chars"):
        Analyzer(max_chars=max_chars)


def test_cli_python_parity_and_character_limit(capsys):
    q, a = "B는 어떤가요?", "A는 권하지 않습니다. B를 추천합니다."
    analyzer = Analyzer(max_chars=10)
    result = analyzer.analyze(q, a, include_spans=True, include_answer_verdict=True)
    assert result["answer_verdict"]["reason"] == "input_too_long"
    assert result["query_sentiment"] == "neutral"
    assert result["answer_evaluations"] is None
    with pytest.raises(ValueError, match="long_input"):
        analyzer.analyze(q, a)
    options = ["analyze", q, "--answer", a, "--max-chars", "10", "--long-input"]
    assert main([*options, "--spans", "--answer-verdict"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == analyzer.analyze(q, a, long_input=True, include_spans=True, include_answer_verdict=True)
    assert result["answer_verdict"]["long_input_used"] is True
    assert main([*options, "--answer-verdict-only"]) == 0
    assert json.loads(capsys.readouterr().out) == {"answer_verdict": result["answer_verdict"]}


def test_failures_isolated_and_visible(monkeypatch):
    def out_of_memory(*args):
        raise MemoryError()
    monkeypatch.setattr("senti_lens.analyzer.interpret", out_of_memory)
    result = Analyzer().analyze("How is A?", "Great.", include_answer_verdict=True)
    assert result["query_sentiment"] == "neutral"
    assert result["analysis_failures"] == {"answer_evaluations": "out_of_memory"}
    assert result["answer_verdict"]["status"] == "failed"
    assert result["answer_verdict"]["reason"] == "out_of_memory"
