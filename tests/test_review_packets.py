import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


def write_rows(path, rows):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


@pytest.fixture
def packet(tmp_path):
    script = Path(__file__).resolve().parents[1] / "data/wildchat-pilot/compare_reviews.py"
    spec = spec_from_file_location("compare_review_packets", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [dict(group_id=f"g{i}", query_language=lang, answer_language=lang,
                 query="A?", answer="Good. Bad.") for i, lang in enumerate(("en", "en", "ko", "en"))]
    pilot, manifest, a, b = [tmp_path / name for name in ("pilot", "manifest", "a", "b")]
    write_rows(pilot, rows)
    manifest.write_text(json.dumps({
        "pilot_sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
        "blind_round_1": [r["group_id"] for r in rows],
    }))
    write_rows(a, rows)
    write_rows(b, reversed(rows))
    return rows, a, b, lambda: module.compare(pilot, manifest, a, b)


def test_empty_packets_cannot_supply_agreement(packet):
    _, _, _, compare = packet
    totals = compare()["total"]
    assert (totals["groups"], totals["query"]["both_labeled"], totals["answer"]["both_reviewed"]) == (4, 0, 0)
    assert totals["query"]["agreement"] is None
    assert totals["answer"]["exact_record_f1"] is None
    assert totals["adjudication_groups"] == {}
    assert totals["confirmation_groups"] == {}
    assert totals["query"]["coverage_a"] == totals["query"]["coverage_b"] == {
        "labeled": 0, "tie": 0, "unspecified": 4,
    }


def test_same_file_cannot_count_as_two_reviewers(packet):
    _, a, b, compare = packet
    b.unlink()
    b.symlink_to(a)
    with pytest.raises(ValueError, match="separate packet"):
        compare()


def test_only_jointly_reviewed_rows_contribute_records(packet):
    rows, a, b, compare = packet
    evidence = lambda start, end: {"source": "answer", "start": start, "end": end}
    good = dict(evidence=evidence(0, 4), aspect=None, target=None, sentiment="positive")
    bad = dict(evidence=evidence(6, 9), aspect=None, target=None, sentiment="negative")
    left = [dict(r, query_sentiment="neutral", answer_evaluations=records)
            for r, records in zip(rows, ([good, bad], [], [good], [bad]))]
    right = [
        dict(rows[0], query_sentiment="positive", answer_evaluations=[bad, good]),
        dict(rows[1], query_sentiment="neutral", answer_evaluations=[good]),
        dict(rows[2], answer_evaluations=[]),
        rows[3],
    ]
    write_rows(a, left)
    write_rows(b, reversed(right))
    report = compare()
    s = report["total"]
    assert s["query"]["agreement"] == 1 / 2
    assert s["query"]["labels_a"]["neutral"] == 4
    assert s["query"]["labels_b"]["positive"] == 1
    assert s["answer"] == {
        "reviewed_a": 4, "reviewed_b": 3, "both_reviewed": 3, "records_a_on_joint_rows": 3,
        "records_b_on_joint_rows": 3, "matched_records": 2, "exact_record_f1": 4 / 6,
    }
    assert s["adjudication_groups"] == {"g0": ["query_sentiment"], "g1": ["answer_evaluations"],
                                       "g2": ["answer_evaluations"]}
    assert s["confirmation_groups"] == {
        "g2": {"query_sentiment": "reviewer_b"},
        "g3": {"query_sentiment": "reviewer_b", "answer_evaluations": "reviewer_b"},
    }
    assert report["languages"]["ko"]["answer"]["exact_record_f1"] == 0
    assert "Good. Bad." not in json.dumps(report)


def test_ties_are_reviewed_and_excluded_from_sentiment_agreement(packet):
    rows, a, b, compare = packet
    write_rows(a, [dict(rows[0], query_review="tie"), dict(rows[1], query_sentiment="neutral"),
                   dict(rows[2], query_review="tie"), rows[3]])
    write_rows(b, [dict(rows[0], query_review="tie"), dict(rows[1], query_review="tie"),
                   dict(rows[2], query_sentiment=None), dict(rows[3], query_sentiment="positive")])
    report = compare()
    total = report["total"]
    query = total["query"]
    assert query["coverage_a"] == query["coverage_b"] == {"labeled": 1, "tie": 2, "unspecified": 1}
    assert query["labels_a"]["neutral"] == 1 and query["labels_b"]["neutral"] == 0
    assert (query["both_reviewed"], query["both_tied"], query["both_labeled"]) == (2, 1, 0)
    assert query["agreement"] is None
    assert total["adjudication_groups"] == {"g1": ["query_review"]}
    assert total["confirmation_groups"] == {
        "g2": {"query_sentiment": "reviewer_b"}, "g3": {"query_sentiment": "reviewer_a"},
    }
    ko = report["languages"]["ko"]
    assert ko["query"]["coverage_a"]["tie"] == 1 and ko["query"]["coverage_b"]["unspecified"] == 1
    assert ko["adjudication_groups"] == {}


def test_metadata_discrepancies_and_coverage_are_independent_of_core_scores(packet):
    rows, a, b, compare = packet
    record = dict(target=dict(source="query", start=0, end=1), aspect=None,
                  evidence=dict(source="answer", start=0, end=4), sentiment="positive")
    reviewed = [dict(row, query_sentiment="neutral", answer_evaluations=[record] if i == 2 else [])
                for i, row in enumerate(rows)]
    write_rows(a, [dict(reviewed[0], query_holder="self", answer_kind="factual_only", query_only_target=False),
                   dict(reviewed[1], query_holder="both"),
                   dict(reviewed[2], query_holder="other", query_only_target=True), reviewed[3]])
    write_rows(b, [dict(reviewed[0], query_holder="other", answer_kind="factual_only", query_only_target=False),
                   dict(reviewed[1], answer_kind="factual_only", query_only_target=False),
                   dict(reviewed[2], query_holder="other", query_only_target=False), reviewed[3]])
    report = compare()
    total = report["total"]
    assert total["query"]["agreement"] == total["answer"]["exact_record_f1"] == 1
    assert total["adjudication_groups"] == {"g0": ["query_holder"], "g2": ["query_only_target"]}
    assert total["confirmation_groups"] == {"g1": {
        "query_holder": "reviewer_b", "answer_kind": "reviewer_a", "query_only_target": "reviewer_a",
    }}
    assert total["metadata"] == {
        "query_holder": dict(specified_a=3, specified_b=2, both_specified=2, matched=1, disagreed=1),
        "answer_kind": dict(specified_a=1, specified_b=2, both_specified=1, matched=1, disagreed=0),
        "query_only_target": dict(specified_a=2, specified_b=3, both_specified=2, matched=1, disagreed=1),
    }
    assert report["languages"]["ko"]["adjudication_groups"] == {"g2": ["query_only_target"]}


@pytest.mark.parametrize(("change", "error"), [
    ("missing", "missing groups"), ("extra", "unexpected groups"),
    ("duplicate", "duplicate"), ("reused_group", "duplicate group"), ("text", "altered answer"),
    ("language", "altered query_language"), ("span", "offsets|start < end"),
])
def test_corrupt_packet_rejected(packet, change, error):
    rows, a, _, compare = packet
    if change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(dict(rows[0], group_id="extra"))
    elif change == "duplicate":
        rows[0] = dict(rows[0], answer_evaluations=[])
        rows.append(dict(rows[0], query_sentiment="negative"))
        del rows[-1]["answer_evaluations"]
    elif change == "reused_group":
        rows.append(dict(rows[0], query="Another question?"))
    elif change == "text":
        rows[0]["answer"] += " "
    elif change == "language":
        rows[0]["query_language"] = "ar"
    else:
        rows[0]["answer_evaluations"] = [dict(
            target=None, aspect=None, sentiment="positive",
            evidence=dict(source="answer", start=0, end=99),
        )]
    write_rows(a, rows)
    with pytest.raises(ValueError, match=error):
        compare()
