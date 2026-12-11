import json

import pytest

from senti_lens.data import Span, VerdictAnnotation, load_jsonl, normalize_inputs, valid_bounds


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


@pytest.fixture
def row():
    return {"group_id": "tea", "query": "  🫖 차는?", "query_language": "ko",
            "answer": "  ชาดี", "answer_language": "th"}


def annotated(row, *bounds, label="positive"):
    spans = [{"source": "answer", "start": start, "end": end} for start, end in bounds]
    return dict(row, answer_verdict={"status": "classified", "label": label, "evidence_spans": spans})


def test_original_character_offsets_and_missing_annotations(tmp_path, row):
    reviewed, unreviewed = load_jsonl(write_rows(tmp_path / "tea", annotated(row, (4, 6)),
                                                 dict(row, group_id="second")))
    assert reviewed.answer_verdict == VerdictAnnotation("classified", "positive", (Span("answer", 4, 6),))
    evidence, = reviewed.answer_verdict.evidence_spans
    assert reviewed.answer[evidence.start:evidence.end] == "ดี"
    assert reviewed.query.startswith("  ") and reviewed.answer.startswith("  ")
    assert unreviewed.answer_verdict is None


@pytest.mark.parametrize("answer", [None, "", " \n\t", "\u2003"])
def test_blank_answer_is_absent(answer, tmp_path):
    query = "  رأيك؟  "
    assert normalize_inputs(query, answer) == (query, None)
    raw = {"query": query, "query_language": "ar", "group_id": "empty", "answer": answer}
    [sample] = load_jsonl(write_rows(tmp_path / "blank", raw))
    assert sample.answer is sample.answer_language is sample.answer_verdict is None


@pytest.mark.parametrize(("change", "error"), [
    ({"query": " \n  "}, "query must"), ({"query": 3}, "query must"),
    ({"group_id": " "}, "group_id"), ({"observation_id": ""}, "observation_id"),
    ({"query_language": "fr"}, "query_language"), ({"answer_language": None}, "answer_language"),
    ({"answer": 3}, "answer must"), ({"answer": None}, "answer_language"),
    ({"query_sentiment": "neutral"}, "unknown example field"),
    ({"answer_evaluations": []}, "unknown example field"),
])
def test_invalid_example_fields_include_path_and_line(tmp_path, row, change, error):
    path = write_rows(tmp_path / "data", row, dict(row, **change))
    with pytest.raises(ValueError, match=error) as report:
        load_jsonl(path)
    assert f"{path}:2:" in str(report.value)


@pytest.mark.parametrize("bounds,error", [
    ((4.0, 5), "integers"), ((False, 5), "integers"), ((4, True), "integers"),
    ((-1, 5), "satisfy"), ((0, 99), "satisfy"), ((4, 4), "satisfy"),
    ((0, 2), "non-whitespace"),
])
def test_invalid_evidence_offsets(tmp_path, row, bounds, error):
    with pytest.raises(ValueError, match=error):
        load_jsonl(write_rows(tmp_path / "data", annotated(row, bounds)))


def test_duplicate_row_and_json_key(tmp_path, row):
    path = tmp_path / "data"
    with pytest.raises(ValueError, match="duplicate example"):
        load_jsonl(write_rows(path, row, row))
    path.write_text('{"query":"a","query":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_jsonl(path)


def test_bounds_include_text_edges_and_reject_empty():
    for length in range(8):
        for start in range(-1, length + 2):
            for end in range(-1, length + 2):
                legal = (start, end) in {(a, b) for a in range(length) for b in range(a + 1, length + 1)}
                assert valid_bounds(start, end, length) == legal


@pytest.mark.parametrize("reverse", [True, False])
def test_complementary_verdict_reviews_merge(tmp_path, row, reverse):
    rows = [row, annotated(row), annotated(row, (2, 4), (4, 6))]
    [merged] = load_jsonl(write_rows(tmp_path / "reviews", *(reversed(rows) if reverse else rows)))
    assert merged.answer_verdict == VerdictAnnotation("classified", "positive",
                                                       (Span("answer", 2, 4), Span("answer", 4, 6)))


def test_reordered_evidence_is_the_same_annotation(tmp_path, row):
    with pytest.raises(ValueError, match="duplicate example"):
        load_jsonl(write_rows(tmp_path / "reviews", annotated(row, (2, 4), (4, 6)),
                              annotated(row, (4, 6), (2, 4))))


@pytest.mark.parametrize("field,change", [("query_language", "en"), ("answer_language", "mixed")])
def test_conflicting_languages_identify_both_source_lines(tmp_path, row, field, change):
    path = write_rows(tmp_path / "labels", row, dict(row, group_id="different"), dict(row, **{field: change}))
    with pytest.raises(ValueError, match=f"conflicting {field}") as error:
        load_jsonl(path)
    assert f"{path}:1" in str(error.value) and f"{path}:3" in str(error.value)


@pytest.mark.parametrize("different_label", [True, False])
def test_verdict_conflicts_identify_reviewed_sources(tmp_path, row, different_label):
    conflicting = annotated(row, (2, 3), label="negative" if different_label else "positive")
    path = write_rows(tmp_path / "labels", row, annotated(row, (4, 6)), conflicting)
    with pytest.raises(ValueError, match="conflicting answer_verdict") as error:
        load_jsonl(path)
    assert f"{path}:2" in str(error.value) and f"{path}:3" in str(error.value)


def test_raw_identity_preserves_original_unicode_and_group(tmp_path, row):
    rows = [dict(row, query="é"), dict(row, query="e\u0301"), dict(row, answer="a"),
            dict(row, answer=" a"), row, dict(row, group_id="different")]
    loaded = load_jsonl(write_rows(tmp_path / "originals", *rows))
    assert [(r.query, r.answer, r.group_id) for r in loaded] == [
        (r["query"], r["answer"], r["group_id"]) for r in rows
    ]


def test_observation_ids_distinguish_repeats_and_reject_changed_text(tmp_path, row):
    a, b = (dict(row, observation_id=id_) for id_ in ("first", "second"))
    path = tmp_path / "repeat"
    assert [r.observation_id for r in load_jsonl(write_rows(path, a, b))] == ["first", "second"]
    with pytest.raises(ValueError, match="observation_id has different input text"):
        load_jsonl(write_rows(path, a, dict(a, answer="different")))
