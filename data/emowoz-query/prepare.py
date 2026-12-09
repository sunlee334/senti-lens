"""Extract a research-only English query sentiment diagnostic from EmoWOZ DialMAGE."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


CHECKSUMS = {
    "emowoz-dialmage.json": "1035f0cf408a513192a08e7e830d2aac50dc74e13c424830b6cd986328a75160",
    "data-split.json": "15a4060a7dd005585af4f64905392724e61d921e74404cc5074fca4069c05c91",
}
LABELS = ("neutral", "negative", "positive")  # EmoWOZ sentiment IDs
CONTACT = re.compile(r"@|https?://|\b\d[\d ()-]{6,}\d\b", re.IGNORECASE)


def source(directory, name):
    contents = (directory / name).read_bytes()
    if hashlib.sha256(contents).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Expected Zenodo record 6506504 version of {name}")
    return json.loads(contents)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def candidates(dialogues, groups):
    by_text = defaultdict(list)
    for group in sorted(groups):
        for index, turn in enumerate(dialogues[group]["log"]):
            votes = turn["emotion"]
            if not votes:  # Only user turns have emotion annotations.
                continue
            human = votes[:-1]
            decision = votes[-1]
            if (len(human) != 3 or len({v["annotator"] for v in human}) != 3
                    or any(v["annotation"] != decision["emotion"] for v in human)):
                continue
            query = turn["text"]
            if not query.strip() or len(query) > 384 or CONTACT.search(query):
                continue
            label = LABELS[decision["sentiment"]]
            row = dict(group_id="dialmage-" + group.removesuffix(".json"),
                       query_language="en", query=query, query_sentiment=label)
            rank = hashlib.sha256(f"emowoz-query-v1/{group}/{index}".encode()).digest()
            by_text[normalized(query)].append((rank, row))
    # Keep one turn per normalized text and omit conflicting labels within this split.
    unique = [min(items, key=lambda item: item[0]) for items in by_text.values()
              if len({row["query_sentiment"] for _, row in items}) == 1]
    return [row for _, row in sorted(unique, key=lambda item: item[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("destination", type=Path, help="a new directory")
    args = parser.parse_args()
    dialogues = source(args.source_dir, "emowoz-dialmage.json")
    splits = source(args.source_dir, "data-split.json")
    train_groups, dev_groups = (set(splits[s]["dialmage"]) for s in ("train", "dev"))
    if train_groups & dev_groups:
        raise ValueError("Official train and development dialogue IDs overlap")
    train = []
    counts = Counter()
    for row in candidates(dialogues, train_groups):
        label = row["query_sentiment"]
        if counts[label] < 60:
            train.append(row)
            counts[label] += 1
    used = {normalized(row["query"]) for row in train}
    dev = [row for row in candidates(dialogues, dev_groups) if normalized(row["query"]) not in used]
    args.destination.mkdir(parents=True, exist_ok=False)
    for split, rows in [("train", train), ("dev", dev)]:
        with (args.destination / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output)


if __name__ == "__main__":
    main()
