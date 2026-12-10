# WildChat reserve for independent review

The reserve contains five conversations each in English, Korean, Arabic, and Thai. Each row contains the conversation ID, language tags, first user question, and first assistant reply. Restoration creates a 20-row file without task annotations. A later evaluation used the five Korean rows with separately recorded whole-answer verdicts. [Korean verdict annotations and evaluation](../wildchat-pilot/README.md#korean-whole-answer-verdicts)

## Source and selection

The December 9, 2026 selection started with WildChat-1M shards 11 and 12. The pilot and development sample had used neither. Before filtering, these two shards contained only three conversations where the conversation and both first-turn language tags were Thai. Shard 0 was the next file considered in numeric order. The final selection pool contained 179,567 rows across the three shards. [Pinned source files](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1/data)

| Language | Eligible rows after checking existing samples | Selected conversations |
| --- | ---: | ---: |
| English | 95,483 | 5 |
| Korean | 815 | 5 |
| Arabic | 959 | 5 |
| Thai | 13 | 5 |

Eligible counts include duplicates within the candidate pool. The selection used the following steps.

1. Require `toxic` and `redacted` to be false for the conversation and first two turns. Require matching language tags, user and assistant roles in that order, nonblank content, a conversation hash, and two turn IDs.
2. Apply the case-insensitive pattern in `selection.excluded_pattern_python_re_ignorecase` in the manifest to each NFKC-normalized text. Exclude matches for URLs, contact details, number sequences, credentials, and the other listed patterns. Exclude control characters except tabs, newlines, and carriage returns.
3. Compare against the 976 rows then available, including the authored examples, 120 previous WildChat rows, TyDi QA, and EmoWOZ. Exclude shared group IDs, turn IDs present in either prior WildChat manifest, matching normalized questions, and matching normalized question-answer pairs. For text matching, apply NFKC, case folding, and whitespace collapse, then trim leading and trailing spaces.
4. Sort by SHA-256 of the UTF-8 string `sentilens-wildchat-reserve-v1/` followed by the conversation hash, with ties broken by filename and zero-based row number. Apply the same deduplication rules within the reserve. Take the first five eligible rows per language. The selection used no topic, length, sentiment, or manual content screening.

Language tags come from automatic identification. The pattern filters cover only some personal information. Semantic overlap from paraphrases or translations and representativeness of this small sample remain unmeasured. [Extraction manifest](manifest.json)

## Restore and verify

Run from the repository root using `uv`. Supply a new destination directory. Add `--shard-dir PATH` to use local copies of the pinned Parquet files.

```bash
uv run data/wildchat-pilot/restore.py data/wildchat-reserve/local \
  --manifest data/wildchat-reserve/manifest.json
```

The output is `data/wildchat-reserve/local/conversations.jsonl`. During preparation, the three source file hashes matched the Hugging Face LFS metadata. An independent extraction and the offline restore produced identical 60,363-byte JSONL files with SHA-256 `a9f22dc037cca008deddb07624d7bd3e1776d1c3840fb12966326cbaa348f193`. The manifest records language, model, row, group and turn IDs, individual UTF-8 content hashes, and the datasets used for overlap checks.

## Attribution and terms

Allen Institute for AI distributes the WildChat database under ODC-By 1.0. Individual conversation content may carry separate rights. [Dataset card](https://huggingface.co/datasets/allenai/WildChat-1M) · [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)
