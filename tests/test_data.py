import json
from pathlib import Path

import pytest

from senti_lens.data import Evaluation, LABELS, Span, load_jsonl, normalize_inputs, valid_bounds


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def span(source, start, end):
    return {"source": source, "start": start, "end": end}


@pytest.fixture
def row():
    return {"group_id": "tea", "query": "  🫖 차는?", "query_language": "ko",
            "answer": "  ชาดี", "answer_language": "th", "query_sentiment": "neutral"}


@pytest.fixture
def review():
    return {"target": span("query", 4, 5), "aspect": None,
            "evidence": span("answer", 4, 6), "sentiment": "positive"}


def test_original_character_offsets_and_missing_annotations(tmp_path, row, review):
    row.update(answer_evaluations=[review], query_sentiment=None)
    [sample] = load_jsonl(write_rows(tmp_path / "tea", row))
    assert sample.query_sentiment is None
    assert sample.evaluations == (Evaluation(Span("query", 4, 5), None, Span("answer", 4, 6), "positive"),)
    evaluation, = sample.evaluations
    assert sample.query[evaluation.target.start:evaluation.target.end] == "차"
    assert sample.answer[evaluation.evidence.start:evaluation.evidence.end] == "ดี"
    assert sample.query.startswith("  ") and sample.answer.startswith("  ")
    assert len({sample, sample}) == 1


@pytest.mark.parametrize("answer", [None, "", " \n\t", "\u2003"])
def test_blank_answer_is_absent(answer, tmp_path):
    query = "  رأيك؟  "
    assert normalize_inputs(query, answer) == (query, None)
    raw = {"query": query, "query_language": "ar", "group_id": "empty", "answer": answer}
    [sample] = load_jsonl(write_rows(tmp_path / "blank", raw))
    assert sample.answer is sample.answer_language is sample.evaluations is None


def test_factual_answer_and_unreviewed_answer_are_distinct(tmp_path, row):
    raw = dict(row, answer_evaluations=[], answer_kind="factual_only")
    reviewed, unseen = load_jsonl(write_rows(tmp_path / "data", raw, dict(row, group_id="unseen")))
    assert reviewed.evaluations == () and reviewed.answer_kind == "factual_only"
    assert unseen.evaluations is None and unseen.answer is not None


@pytest.mark.parametrize(("change", "error"), [
    ({"query": " \n  "}, "query must"),
    ({"query": 3}, "query must"),
    ({"group_id": " "}, "group_id"),
    ({"query_language": "fr"}, "query_language"),
    ({"answer_language": None}, "answer_language"),
    ({"answer": 3}, "answer must"),
    ({"answer": None}, "answer_language"),
    ({"answer": None, "answer_language": None, "answer_evaluations": []}, "answer_evaluations"),
    ({"answer_evaluations": None}, "reviewed answer"),
    ({"answer_evaluations": {"reviewed": False}}, "reviewed answer"),
    ({"query_sentiment": "other"}, "query_sentiment"),
    ({"query_holder": "ai"}, "query_holder"),
    ({"answer_kind": "positive"}, "answer_kind"),
    ({"answer_kind": "factual_only"}, "factual_only"),
    ({"answer_evaluations": [None]}, "evaluation must"),
    ({"answer_evaluation": []}, "unknown example field"),
    ({"partially_reviewed": True, "answer_evaluations": []}, "unknown example field"),
])
def test_invalid_example_fields_include_path_and_line(tmp_path, row, change, error):
    path = write_rows(tmp_path / "data", row, dict(row, **change))
    with pytest.raises(ValueError, match=error) as report:
        load_jsonl(path)
    assert f"{path}:2:" in str(report.value)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("target", span("query", 4.0, 5), "integers"),
    ("target", span("query", False, 5), "integers"),
    ("target", span("query", 4, True), "integers"),
    ("target", span("query", -1, 5), "satisfy"),
    ("target", span("query", 0, 99), "satisfy"),
    ("target", span("query", 4, 4), "satisfy"),
    ("aspect", span("answer", 0, 2), "non-whitespace"),
    ("aspect", "tea", "must be an object"),
    ("evidence", span("query", 4, 5), "evidence.source"),
    ("evidence", None, "must be an object"),
    ("sentiment", "other", "sentiment"),
])
def test_invalid_evaluation(tmp_path, row, review, field, value, error):
    review[field] = value
    with pytest.raises(ValueError, match=error):
        load_jsonl(write_rows(tmp_path / "data", dict(row, answer_evaluations=[review])))


def test_required_link_fields_cannot_be_omitted(tmp_path, row, review):
    del review["aspect"]
    with pytest.raises(ValueError, match="missing aspect"):
        load_jsonl(write_rows(tmp_path / "data", dict(row, answer_evaluations=[review])))


def test_same_evidence_can_judge_two_targets(tmp_path, row, review):
    alternative = dict(review, target=None, sentiment="negative")
    [sample] = load_jsonl(write_rows(tmp_path / "data", dict(row, answer_evaluations=[review, alternative])))
    first, second = sample.evaluations
    assert first.evidence == second.evidence
    assert first.target != second.target and first.sentiment != second.sentiment


@pytest.mark.parametrize("sentiment", ["positive", "negative"])
def test_duplicate_or_conflicting_link_rejected(tmp_path, row, review, sentiment):
    other = dict(review, sentiment=sentiment)
    with pytest.raises(ValueError, match="duplicate target/aspect/evidence"):
        load_jsonl(write_rows(tmp_path / "data", dict(row, answer_evaluations=[review, other])))


def test_duplicate_row_and_json_key(tmp_path, row):
    path = tmp_path / "data"
    with pytest.raises(ValueError, match="duplicate example"):
        load_jsonl(write_rows(path, row, row))
    path.write_text('{"query":"a","query":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_jsonl(path)


def test_mixed_language_tag_and_missing_labels(tmp_path):
    [sample] = load_jsonl(write_rows(tmp_path / "data", {
        "query": "오늘 너무 happy!", "query_language": "mixed", "group_id": "switch",
    }))
    assert sample.query_language == "mixed" and sample.query_sentiment is None
    assert sample.answer is None and sample.evaluations is None


def test_bounds_include_text_edges_and_reject_empty():
    for length in range(8):
        for start in range(-1, length + 2):
            for end in range(-1, length + 2):
                legal = (start, end) in {(a, b) for a in range(length) for b in range(a + 1, length + 1)}
                assert valid_bounds(start, end, length) == legal


def test_example_splits_cover_languages_labels_and_disjoint_scenarios():
    directory = Path(__file__).resolve().parents[1] / "examples"
    train, held_out = (load_jsonl(directory / f"{split}.jsonl") for split in ("train", "eval"))
    assert {s.group_id for s in train}.isdisjoint(s.group_id for s in held_out)
    languages = {"en", "ko", "ar", "th"}
    for split in (train, held_out):
        for group_id in {s.group_id for s in split}:
            assert {s.query_language for s in split if s.group_id == group_id} == languages
        for language in languages:
            subset = [s for s in split if s.query_language == language]
            assert {s.query_sentiment for s in subset if s.query_sentiment} == set(LABELS)
            assert {e.sentiment for s in subset for e in s.evaluations or ()} == set(LABELS)
            assert {s.query_holder for s in subset} >= {"self", "other", "both"}
            assert any(s.answer_kind == "factual_only" for s in subset)
            assert any(s.answer is None for s in subset)
    assert any(s.answer and s.evaluations is None for s in train)
    assert any(s.query_sentiment is None and s.evaluations == () for s in train)


@pytest.mark.parametrize("reverse", [False, True])
def test_complementary_reviews_merge_once_in_either_order(tmp_path, row, review, reverse):
    first = dict(row, query_holder="self")
    second = dict(row, query_sentiment=None, answer_evaluations=[review], query_only_target=True)
    pair = [first, second]
    path = write_rows(tmp_path / "data", *(reversed(pair) if reverse else pair))
    [sample] = load_jsonl(path)
    assert sample.query_sentiment == "neutral" and sample.query_holder == "self"
    assert sample.query_only_target is True and len(sample.evaluations) == 1
    assert sample.query_review is None and sample.answer_kind is None
    with pytest.raises(ValueError, match="duplicate group observation") as error:
        load_jsonl(path, merge_complementary=False)
    assert f"{path}:1" in str(error.value) and f"{path}:2" in str(error.value)


@pytest.mark.parametrize("field,first,second", [
    ("query_sentiment", "positive", "negative"),
    ("query_holder", "self", "both"),
    ("query_language", "ko", "en"),
    ("answer_language", "th", "mixed"),
    ("query_only_target", True, False),
    ("answer_evaluations", [], None),  # None here selects the non-empty fixture.
])
def test_conflicting_annotations_identify_both_source_lines(tmp_path, row, review, field, first, second):
    base = dict(row, answer_evaluations=[review])
    a = dict(base, **{field: first})
    b = dict(base, **{field: second if second is not None else [review]})
    path = write_rows(tmp_path / "labels", a, dict(row, group_id="different"), b)
    with pytest.raises(ValueError, match=f"conflicting {field}") as error:
        load_jsonl(path)
    assert f"{path}:1" in str(error.value) and f"{path}:3" in str(error.value)


def test_raw_identity_preserves_original_unicode_and_group(tmp_path, row):
    rows = [dict(row, query="é"), dict(row, query="e\u0301"), dict(row, answer="a"),
            dict(row, answer=" a"), row, dict(row, group_id="different")]
    loaded = load_jsonl(write_rows(tmp_path / "originals", *rows))
    assert [(r.query, r.answer, r.group_id) for r in loaded] == [
        (r["query"], r["answer"], r["group_id"]) for r in rows
    ]
    base = {"group_id": "x", "query_language": "ar", "query": "رأي؟"}
    [merged] = load_jsonl(write_rows(tmp_path / "absent", dict(base, answer="  ", query_holder="self"),
                                    dict(base, query_sentiment="neutral")))
    assert merged.answer is None and merged.query_holder == "self" and merged.query_sentiment == "neutral"


def test_three_partial_rows_report_actual_conflicting_sources(tmp_path, row):
    rows = [dict(row, query_sentiment=None), row, dict(row, query_sentiment="negative")]
    path = write_rows(tmp_path / "triad", *rows)
    with pytest.raises(ValueError, match="conflicting query_sentiment") as error:
        load_jsonl(path)
    assert f"{path}:2" in str(error.value) and f"{path}:3" in str(error.value)


@pytest.mark.parametrize("review_state", ["positive", "resolved", True])
def test_invalid_query_review_state(tmp_path, row, review_state):
    with pytest.raises(ValueError, match="query_review"):
        load_jsonl(write_rows(tmp_path / "invalid", dict(row, query_review=review_state)))


def test_reviewed_tie_distinct_from_unreviewed_and_conflicts_with_labels(tmp_path, row):
    tie = dict(row, query_sentiment=None, query_review="tie", answer_evaluations=[])
    not_reviewed = dict(row, group_id="other", query_sentiment=None)
    both = load_jsonl(write_rows(tmp_path / "two", tie, not_reviewed))
    assert [r.query_review for r in both] == ["tie", None]
    assert both[0].evaluations == ()
    for pair in ([tie, row], [row, tie]):
        path = write_rows(tmp_path / "conflict", *pair)
        with pytest.raises(ValueError, match="query_review=tie.*query_sentiment") as error:
            load_jsonl(path)
        assert f"{path}:1" in str(error.value) and f"{path}:2" in str(error.value)
    with pytest.raises(ValueError, match="query_review=tie.*query_sentiment"):
        load_jsonl(write_rows(tmp_path / "single", dict(row, query_review="tie")))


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
