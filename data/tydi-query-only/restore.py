# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow>=16"]
# ///
"""Rebuild the question-only JSONL from the selected TyDi QA validation rows."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from urllib.request import urlopen

import pyarrow.parquet as pq


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="use an existing copy of the source Parquet")
    parser.add_argument("--output", type=Path, default=folder / "local/questions.jsonl")
    args = parser.parse_args()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    with (args.source.open("rb") if args.source else TemporaryFile()) as stream:
        if not args.source:
            with urlopen(manifest["source"], timeout=120) as response:
                shutil.copyfileobj(response, stream)
            stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != manifest["source_sha256"]:
            raise ValueError("source Parquet checksum mismatch")
        stream.seek(0)
        table = pq.read_table(stream, columns=["document_url", "question_text"])
    lines = []
    for language, indices in manifest["row_indices"].items():
        for row in table.take(indices).to_pylist():
            group = "tydi-" + hashlib.sha256(row["document_url"].encode()).hexdigest()
            entry = dict(group_id=group, query_language=language, query=row["question_text"])
            lines.append(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    payload = "".join(lines).encode()
    if hashlib.sha256(payload).hexdigest() != manifest["output_sha256"]:
        raise ValueError("extracted question checksum mismatch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
