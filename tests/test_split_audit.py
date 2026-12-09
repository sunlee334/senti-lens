import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples/check_splits.py"


def write_split(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for group, lang, query, answer in rows:
            row = dict(group_id=group, query_language=lang, query=query)
            if answer is not None:
                row.update(answer=answer, answer_language=lang)
            print(json.dumps(row, ensure_ascii=False), file=stream)
    return path


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_each_split_pair_reports_unique_collisions_and_only_group_ids(tmp_path):
    train = write_split(tmp_path / "train", [
        ("a1", "en", "Ｓtraße　TIP?", "ＣＡＦÉ\n  OK"),
        ("a2", "en", "STRASSE tip?", "Another answer"),
        ("a3", "en", "No answer?", None),
        ("shared", "en", "An apple?", "Yes"),
    ])
    dev = write_split(tmp_path / "dev", [
        ("d1", "en", "strasse tip?", "café OK"),
        ("d2", "en", "strasse TIP?", "Café ok"),
        ("d3", "en", " No  ANSWER? ", None),
        ("shared", "ko", "사과인가요?", "네"),
    ])
    test = write_split(tmp_path / "test", [("t1", "en", "Strasse  tip?", "Private third answer")])
    result = run(f"train={train}", f"dev={dev}", f"test={test}")
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["leakage"] is True
    assert report["splits"]["dev"] == {
        "examples": 4, "groups": 4, "query_languages": {"en": 3, "ko": 1},
        "answer_languages": {"en": 2, "ko": 1}, "missing_answers": 1,
    }
    by_pair = {tuple(pair["splits"]): pair["overlaps"] for pair in report["comparisons"]}
    train_dev = by_pair["train", "dev"]
    assert train_dev["group_ids"] == {"shared_values": 1, "matching_groups": [
        {"train": ["shared"], "dev": ["shared"]},
    ]}
    assert train_dev["queries"] == {"shared_values": 2, "matching_groups": [
        {"train": ["a1", "a2"], "dev": ["d1", "d2"]},
        {"train": ["a3"], "dev": ["d3"]},
    ]}
    assert train_dev["query_answer_pairs"] == {"shared_values": 2, "matching_groups": [
        {"train": ["a1"], "dev": ["d1", "d2"]}, {"train": ["a3"], "dev": ["d3"]},
    ]}
    assert len(by_pair) == 3
    for name in ("train", "dev"):
        other = by_pair[name, "test"]
        assert other["queries"]["shared_values"] == 1
        assert other["group_ids"]["shared_values"] == other["query_answer_pairs"]["shared_values"] == 0
    for private in ("strasse tip", "third answer", "사과", "café", "no answer?"):
        assert private not in result.stdout.casefold()


def test_disjoint_groups_and_texts_exit_successfully(tmp_path):
    train = write_split(tmp_path / "train", [
        ("a", "en", "Apple?", "Yes"), ("a", "ko", "사과인가요?", "네"),
    ])
    dev = write_split(tmp_path / "dev", [("b", "ar", "تفاحة؟", None)])
    result = run(f"train={train}", f"dev={dev}")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["splits"]["train"]["examples"] == 2
    assert report["splits"]["train"]["groups"] == 1
    assert report["leakage"] is False
    for stats in report["comparisons"][0]["overlaps"].values():
        assert stats == {"shared_values": 0, "matching_groups": []}


@pytest.mark.parametrize(("args", "message"), [
    (["x=a"], "at least two"), (["x=a", "x=b"], "Duplicate split name"),
    (["x=a", "b"], "Expected NAME=PATH"),
])
def test_invalid_split_arguments_are_not_reported_as_leakage(args, message):
    result = run(*args)
    assert result.returncode == 2 and not result.stdout
    assert message in result.stderr
