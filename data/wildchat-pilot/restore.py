# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow>=16"]
# ///
"""Restore the recorded first turns from the pinned public WildChat shards."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_shard(path, records):
    wanted = {record["row"]: record for record in records}
    found = {}
    offset = 0
    columns = ["conversation_hash", "conversation.list.element.role",
               "conversation.list.element.content", "conversation.list.element.turn_identifier"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        end = offset + batch.num_rows
        for index in [i for i in wanted if offset <= i < end]:
            record = wanted.pop(index)
            source = batch.slice(index - offset, 1).to_pylist()[0]
            question, answer = source["conversation"][:2]
            group = record["group_id"]
            if (group != "wildchat-" + source["conversation_hash"]
                    or [question["role"], answer["role"]] != ["user", "assistant"]
                    or [question["turn_identifier"], answer["turn_identifier"]] != record["turn_ids"]):
                raise ValueError(f"Source turn mismatch at {path.name} row {index}")
            found[group] = dict(group_id=group, query_language=record["language"],
                                answer_language=record["language"], query=question["content"],
                                answer=answer["content"])
        if not wanted:
            break
        offset = end
    if wanted:
        raise ValueError(f"Missing source rows in {path.name}")
    return found


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for row in rows).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the unannotated files")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"),
                        help="source selection (defaults to the original pilot)")
    parser.add_argument("--shard-dir", type=Path, help="read downloaded original shards offline")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error(f"destination already exists: {args.destination}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = manifest["records"]
    base = f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/data"
    found = {}
    with tempfile.TemporaryDirectory() as temporary:
        for name, checksum in manifest["shards"].items():
            if Path(name).name != name or name in {"", ".", ".."}:
                raise ValueError("Expected a shard filename in the manifest")
            if args.shard_dir:
                path = args.shard_dir / name
            else:
                path = Path(temporary) / name
                with urlopen(f"{base}/{name}", timeout=120) as source, path.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if sha256_file(path) != checksum:
                raise ValueError(f"Checksum mismatch for {name}")
            found.update(read_shard(path, [r for r in records if r["shard"] == name]))
            if not args.shard_dir:
                path.unlink()
    payload = jsonl(found[r["group_id"]] for r in records)
    checksum = manifest.get("corpus_sha256") or manifest["pilot_sha256"]
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Extracted corpus checksum mismatch")
    args.destination.mkdir(parents=True)
    if "blind_round_1" not in manifest:
        (args.destination / "conversations.jsonl").write_bytes(payload)
        return
    (args.destination / "pilot.jsonl").write_bytes(payload)
    for reviewer in ("a", "b"):
        def order(group):
            return hashlib.sha256(f"{reviewer}/{group}".encode()).digest()

        groups = sorted(manifest["blind_round_1"], key=order)
        (args.destination / f"reviewer-{reviewer}.jsonl").write_bytes(jsonl(found[g] for g in groups))


if __name__ == "__main__":
    main()
