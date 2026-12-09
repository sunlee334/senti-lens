"""Guard the split boundaries and the authored contrasts in the example corpus."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from senti_lens.data import load_jsonl


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LANGUAGES = {"en", "ko", "ar", "th"}


@pytest.fixture(scope="module")
def corpus():
    return {
        split: [json.loads(line) for line in (EXAMPLES / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        for split in ("train", "eval", "test")
    }


@pytest.mark.parametrize("split", ["train", "eval", "test"])
def test_all_examples_load_through_public_api(corpus, split):
    assert len(load_jsonl(EXAMPLES / f"{split}.jsonl")) == len(corpus[split])


def test_each_split_owns_its_groups_and_input_pairs(corpus):
    for left, right in combinations(corpus.values(), 2):
        assert {r["group_id"] for r in left}.isdisjoint(r["group_id"] for r in right)
        assert {(r["query"], r.get("answer")) for r in left}.isdisjoint(
            (r["query"], r.get("answer")) for r in right
        )


def test_parallel_groups_and_review_annotations(corpus):
    for split in corpus.values():
        for group in {r["group_id"] for r in split}:
            counts = Counter(r["query_language"] for r in split if r["group_id"] == group)
            assert set(counts) == LANGUAGES
            assert len(set(counts.values())) == 1
        for row in split:
            reviews = row.get("answer_evaluations")
            if reviews is None:
                assert "query_only_target" not in row
                continue
            assert type(row["query_only_target"]) is bool
            if row["query_only_target"]:
                assert any(e["target"] and e["target"]["source"] == "query" for e in reviews)
            for review in reviews:
                for role in ("target", "aspect", "evidence"):
                    span = review[role]
                    if span is None:
                        assert role != "evidence"
                        continue
                    text = row[span["source"]]
                    assert 0 <= span["start"] < span["end"] <= len(text)
                    assert text[span["start"]:span["end"]].strip()
                    if role == "evidence":
                        assert span["source"] == "answer"


@pytest.mark.parametrize(("language", "positive", "negative"), [
    ("en", ("Fenn", "the former impressed me"), ("Juno", "the latter disappointed me")),
    ("ko", ("펜", "전자는 인상적이었고"), ("주노", "후자는 실망스러웠어요")),
    ("ar", ("فين", "أعجبني الأول"), ("جونو", "خيب الثاني أملي")),
    ("th", ("เฟน", "ร้านแรกน่าประทับใจ"), ("จูโน", "ร้านหลังน่าผิดหวัง")),
])
def test_cafe_gold_preserves_each_referent_and_its_own_verdict(corpus, language, positive, negative):
    row, = (r for r in corpus["eval"] if r["group_id"] == "cafe-audition" and r["query_language"] == language)
    actual = set()
    for review in row["answer_evaluations"]:
        target, evidence = review["target"], review["evidence"]
        assert target["source"] == evidence["source"] == "answer"
        name = row["answer"][target["start"]:target["end"]]
        clause = row["answer"][evidence["start"]:evidence["end"]]
        actual.add((review["sentiment"], name, clause))
    assert actual == {("positive", *positive), ("negative", *negative)}


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_test_split_supports_each_reported_breakdown(corpus, language):
    rows = [r for r in corpus["test"] if r["query_language"] == language]
    assert {r["query_sentiment"] for r in rows} == {"negative", "neutral", "positive"}
    assert {r.get("query_holder") for r in rows} >= {"self", "other", "both"}
    reviewed = [r for r in rows if isinstance(r.get("answer_evaluations"), list)]
    links = [e for r in reviewed for e in r["answer_evaluations"]]
    assert {e["sentiment"] for e in links} == {"negative", "neutral", "positive"}
    assert any(r.get("answer_kind") == "factual_only" and r["answer_evaluations"] == [] for r in reviewed)
    assert any(r.get("answer_kind") is None and r["answer_evaluations"] == [] for r in reviewed)
    assert any(e["target"] is None for e in links)
    query_only_rows = [r for r in reviewed if r["query_only_target"]]
    sources = [
        {e["target"]["source"] for e in r["answer_evaluations"] if e["target"]}
        for r in query_only_rows
    ]
    assert {"query", "answer"} in sources


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_training_contrasts_distinguish_holders_endorsement_and_ambiguity(corpus, language):
    rows = [r for r in corpus["train"] if r["query_language"] == language]
    holders = [r for r in rows if r["group_id"] == "pottery-class"]
    assert {(r["query_holder"], r["query_sentiment"]) for r in holders} == {
        ("other", "neutral"), ("self", "positive"), ("both", "negative")
    }
    tent = [r for r in rows if r["group_id"] == "tent-stitching"]
    assert len({r["query"] for r in tent}) == 1
    assert {tuple(e["sentiment"] for e in r["answer_evaluations"]) for r in tent} == {
        (), ("positive",), ("negative",)
    }
    flutes = [r["answer_evaluations"] for r in rows if r["group_id"] == "flute-tryout"]
    assert any(len(links) == 1 and links[0]["target"] is None for links in flutes)
    assert sum({e["sentiment"] for e in links} == {"negative", "positive"} for links in flutes) == 2
