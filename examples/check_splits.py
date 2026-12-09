"""Check every pair of named JSONL splits for shared groups, queries, and query-answer pairs."""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from senti_lens import load_jsonl


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def index_split(path):
    examples = load_jsonl(path)
    indices = {key: defaultdict(set) for key in ("group_ids", "queries", "query_answer_pairs")}
    query_languages, answer_languages = Counter(), Counter()
    for row in examples:
        query = normalized(row.query)
        answer = normalized(row.answer) if row.answer is not None else None
        indices["group_ids"][row.group_id].add(row.group_id)
        indices["queries"][query].add(row.group_id)
        indices["query_answer_pairs"][(query, answer)].add(row.group_id)
        query_languages[row.query_language] += 1
        if row.answer_language is not None:
            answer_languages[row.answer_language] += 1

    return indices, {
        "examples": len(examples),
        "groups": len(indices["group_ids"]),
        "query_languages": dict(sorted(query_languages.items())),
        "answer_languages": dict(sorted(answer_languages.items())),
        "missing_answers": len(examples) - sum(answer_languages.values()),
    }


def shared_values(left_name, left, right_name, right):
    shared = left.keys() & right.keys()
    group_pairs = sorted((sorted(left[key]), sorted(right[key])) for key in shared)
    return {
        "shared_values": len(shared),
        "matching_groups": [{left_name: a, right_name: b} for a, b in group_pairs],
    }


def audit_splits(splits):
    """Audit named paths and return JSON-safe counts and group IDs for each collision."""
    if len(splits) < 2:
        raise ValueError("Supply at least two named splits")
    indices, counts = {}, {}
    for name, path in splits.items():
        indices[name], counts[name] = index_split(path)

    comparisons = []
    leakage = False
    for left, right in combinations(splits, 2):
        overlaps = {
            key: shared_values(left, index, right, indices[right][key])
            for key, index in indices[left].items()
        }
        if any(item["shared_values"] for item in overlaps.values()):
            leakage = True
        comparisons.append({"splits": [left, right], "overlaps": overlaps})
    return {
        "leakage": leakage,
        "normalization": "Exact group IDs. Text uses Unicode NFKC, casefolding and whitespace collapse. "
                         "A missing answer counts as null when comparing pairs.",
        "limitations": "Translations and paraphrases require a shared group ID or an exact normalized text match.",
        "splits": counts,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", metavar="NAME=PATH",
                        help="A named SentiLens JSONL file, e.g. train=examples/train.jsonl")
    args = parser.parse_args()
    splits = {}
    for spec in args.splits:
        name, separator, path = spec.partition("=")
        if not separator or not name.strip() or not path.strip():
            parser.error("Expected NAME=PATH for each split")
        if name in splits:
            parser.error(f"Duplicate split name: {name}")
        splits[name] = Path(path)
    try:
        report = audit_splits(splits)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["leakage"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
