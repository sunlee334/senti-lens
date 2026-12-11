"""Join the Korean verdict annotations to locally restored WildChat JSONL."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="Restored conversation JSONL files")
    parser.add_argument("--annotations", type=Path, default=Path(__file__).with_name("verdict-reviews-ko.json"),
                        help="Verdict annotations keyed by conversation group")
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    rows = {}
    for source in args.sources:
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                group = row["group_id"]
                if group in annotations:
                    if group in rows:
                        parser.error(f"Duplicate reviewed group: {group}")
                    rows[group] = {**row, "answer_verdict": annotations[group]}
    missing = annotations.keys() - rows.keys()
    if missing:
        parser.error(f"Missing reviewed groups: {', '.join(sorted(missing))}")
    for row in rows.values():
        print(json.dumps(row, ensure_ascii=False), file=sys.stdout)


if __name__ == "__main__":
    main()
