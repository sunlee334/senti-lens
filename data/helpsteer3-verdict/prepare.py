"""Restore pinned HelpSteer3 response pairs with reviewed verdicts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from senti_lens.data import normalize_inputs, normalized_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing the upstream .jsonl.gz files")
    parser.add_argument("destination", type=Path, help="new directory for the reviewed JSONL splits")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error(f"Destination already exists: {args.destination}")
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    outputs = {split: [] for split in ("train", "dev", "test", "blind", "confirmation")}
    queries = set()
    for filename, source in manifest["files"].items():
        path = args.source / filename
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != source["sha256"]:
            parser.error(f"Checksum mismatch for {path}")
        wanted = {record["row"]: record for record in source["reviews"]}
        if len(wanted) != len(source["reviews"]):
            parser.error(f"Duplicate reviewed rows in {filename}")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                review = wanted.pop(index, None)
                if review is None:
                    continue
                row = json.loads(line)
                context = row["context"]
                if row["language"] != "korean" or len(context) != 1 or context[0]["role"] != "user":
                    parser.error(f"Unexpected source context at {filename} row {index}")
                query = context[0]["content"]
                fingerprint = hashlib.sha256(normalized_text(query).encode("utf-8")).hexdigest()
                if fingerprint in queries:
                    parser.error(f"Duplicate normalized question at {filename} row {index}")
                queries.add(fingerprint)
                for name, label in zip(("response1", "response2"), review["labels"], strict=True):
                    _, answer = normalize_inputs(query, row[name])
                    if answer is None:
                        parser.error(f"Missing reviewed answer at {filename} row {index}")
                    outputs[review["split"]].append({
                        "group_id": f"helpsteer3-{fingerprint}", "observation_id": name,
                        "query_language": "ko", "answer_language": "ko", "query": query, "answer": answer,
                        "answer_verdict": {"status": "classified" if label else "needs_review", "label": label},
                    })
                if not wanted:
                    break
        if wanted:
            parser.error(f"Missing reviewed rows in {filename}")
    args.destination.mkdir(parents=True)
    for split, rows in outputs.items():
        with (args.destination / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
