"""Compare two first-round WildChat annotation packets against the recorded pilot."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from senti_lens import load_jsonl
from senti_lens.data import LABELS


def index_rows(path):
    indexed = {}
    for row in load_jsonl(path, merge_complementary=False):
        if row.group_id in indexed:
            raise ValueError(f"{path}: duplicate group {row.group_id}")
        indexed[row.group_id] = row
    return indexed


def note_missing(field, present_a, present_b, missing):
    if present_a != present_b:
        missing[field] = "reviewer_b" if present_a else "reviewer_a"


def query_status(row):
    if row.query_sentiment is not None:
        return "labeled"
    return "tie" if row.query_review == "tie" else "unspecified"


def compare_metadata(a, b, counts, reasons, missing):
    for field, count in counts.items():
        value_a, value_b = getattr(a, field), getattr(b, field)
        present_a, present_b = value_a is not None, value_b is not None
        count["specified_a"] += present_a
        count["specified_b"] += present_b
        note_missing(field, present_a, present_b, missing)
        if present_a and present_b:
            count["both_specified"] += 1
            if value_a == value_b:
                count["matched"] += 1
            else:
                count["disagreed"] += 1
                reasons.append(field)


def summarize(pairs):
    labels_a = dict.fromkeys(LABELS, 0)
    labels_b = dict.fromkeys(LABELS, 0)
    coverage_a = dict.fromkeys(("labeled", "tie", "unspecified"), 0)
    coverage_b = coverage_a.copy()
    metadata = {field: dict.fromkeys(("specified_a", "specified_b", "both_specified", "matched", "disagreed"), 0)
                for field in ("query_holder", "answer_kind", "query_only_target")}
    comparable = query_matches = reviewed_a = reviewed_b = both_reviewed = 0
    both_query_reviewed = both_tied = 0
    records_a = records_b = record_matches = 0
    disputes = {}
    confirmations = {}
    for a, b in pairs:
        reasons = []
        missing = {}
        status_a, status_b = query_status(a), query_status(b)
        coverage_a[status_a] += 1
        coverage_b[status_b] += 1
        query_a, query_b = status_a != "unspecified", status_b != "unspecified"
        note_missing("query_sentiment", query_a, query_b, missing)
        both_query_reviewed += query_a and query_b
        if a.query_sentiment is not None:
            labels_a[a.query_sentiment] += 1
        if b.query_sentiment is not None:
            labels_b[b.query_sentiment] += 1
        if a.query_sentiment is not None and b.query_sentiment is not None:
            comparable += 1
            if a.query_sentiment == b.query_sentiment:
                query_matches += 1
            else:
                reasons.append("query_sentiment")
        elif status_a == status_b == "tie":
            both_tied += 1
        elif query_a and query_b:
            reasons.append("query_review")

        note_missing("answer_evaluations", a.evaluations is not None, b.evaluations is not None, missing)
        reviewed_a += a.evaluations is not None
        reviewed_b += b.evaluations is not None
        if a.evaluations is not None and b.evaluations is not None:
            both_reviewed += 1
            left, right = set(a.evaluations), set(b.evaluations)
            records_a += len(left)
            records_b += len(right)
            record_matches += len(left & right)
            if left != right:
                reasons.append("answer_evaluations")
        compare_metadata(a, b, metadata, reasons, missing)
        if reasons:
            disputes[a.group_id] = reasons
        if missing:
            confirmations[a.group_id] = missing
    denominator = records_a + records_b
    return {
        "groups": len(pairs),
        "query": {
            "labels_a": labels_a, "labels_b": labels_b,
            "coverage_a": coverage_a, "coverage_b": coverage_b,
            "both_reviewed": both_query_reviewed, "both_tied": both_tied,
            "both_labeled": comparable, "matched": query_matches,
            "agreement": query_matches / comparable if comparable else None,
        },
        "answer": {
            "reviewed_a": reviewed_a, "reviewed_b": reviewed_b, "both_reviewed": both_reviewed,
            "records_a_on_joint_rows": records_a, "records_b_on_joint_rows": records_b,
            "matched_records": record_matches,
            "exact_record_f1": 2 * record_matches / denominator if denominator else None,
        },
        "metadata": metadata,
        "adjudication_groups": disputes,
        "confirmation_groups": confirmations,
    }


def compare(pilot, manifest, reviewer_a, reviewer_b):
    if Path(reviewer_a).samefile(reviewer_b):
        raise ValueError("Select a separate packet for each reviewer")
    source = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if hashlib.sha256(Path(pilot).read_bytes()).hexdigest() != source["pilot_sha256"]:
        raise ValueError("The reference pilot checksum differs from the manifest")
    reference = index_rows(pilot)
    groups = source["blind_round_1"]
    expected = set(groups)
    if not groups or len(expected) != len(groups) or expected - reference.keys():
        raise ValueError("Invalid first-round group IDs in the manifest")
    packets = [index_rows(p) for p in (reviewer_a, reviewer_b)]
    for path, rows in zip((reviewer_a, reviewer_b), packets):
        if rows.keys() != expected:
            missing, extra = sorted(expected - rows.keys()), sorted(rows.keys() - expected)
            raise ValueError(f"{path}: missing groups {missing}, unexpected groups {extra}")
        for group, row in rows.items():
            original = reference[group]
            for field in ("query", "answer", "query_language", "answer_language"):
                if getattr(row, field) != getattr(original, field):
                    raise ValueError(f"{path}: altered {field} in {group}")
    pairs = [(packets[0][group], packets[1][group]) for group in groups]
    by_language = defaultdict(list)
    for a, b in pairs:
        by_language[a.query_language].append((a, b))
    return {"total": summarize(pairs),
            "languages": {lang: summarize(rows) for lang, rows in by_language.items()}}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewer_a", type=Path)
    parser.add_argument("reviewer_b", type=Path)
    parser.add_argument("--pilot", type=Path, default=root / "local/pilot.jsonl")
    parser.add_argument("--manifest", type=Path, default=root / "manifest.json")
    args = parser.parse_args()
    try:
        report = compare(args.pilot, args.manifest, args.reviewer_a, args.reviewer_b)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
