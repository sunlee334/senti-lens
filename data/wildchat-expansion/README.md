# WildChat development sample

This sample adds ten recorded user questions and GPT replies per language in English, Korean, Arabic, and Thai. Each row contains the first user turn and the immediately following assistant turn from a different conversation. The restored JSONL omits verdict annotations to mark the rows as unreviewed. The sample supports model development and independent annotation. Its selection does not establish population frequencies or deployment accuracy.

| Language | Pairs | Query length | Queries over 384 | Combined length | Pairs over 384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 10 | 33 to 636 | 1 | 125 to 3,848 | 9 |
| Korean | 10 | 8 to 622 | 1 | 210 to 2,810 | 9 |
| Arabic | 10 | 32 to 533 | 2 | 609 to 3,048 | 10 |
| Thai | 10 | 21 to 93 | 0 | 108 to 2,532 | 8 |

Lengths count original Unicode code points. Selection included factual questions, comparisons, recommendations, and explanations without length caps or length quotas.

## Source and selection

On December 9, 2026, the selection examined six Parquet files from the pinned WildChat-1M revision that the original pilot had not used. The selected rows came from shards 5, 6, 8, and 9. The selection checked turn roles, matching language tags, and nonblank text. It excluded conversations flagged as redacted or toxic and applied pattern filters for contact details. English, Korean, and Arabic used general topic keywords. The Thai pool was small enough to use without a keyword filter. Restored turns preserve source text and use the source's automatic language tags. [Pinned WildChat revision](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1) · [WildChat paper](https://arxiv.org/abs/2405.01470)

All 40 conversation hashes and first-turn IDs differ from those in the 80-pair pilot. Comparison with the 936 rows then available across the authored examples, WildChat pilot, TyDi QA, and EmoWOZ found no matching questions after NFKC normalization, case folding, and whitespace normalization. The audit also compared text without punctuation and inspected the closest same-language questions. Check paraphrases and translations when assigning future splits. [Selected rows and checksums](manifest.json)

## Restore

Run this command from the repository root with `uv`. `uv` supplies the script's declared PyArrow dependency. The script verifies the source SHA-256 checksums, turn IDs, roles, and final JSONL checksum, then writes `data/wildchat-expansion/local/conversations.jsonl`. Choose a new destination to preserve existing annotations.

```bash
uv run data/wildchat-pilot/restore.py data/wildchat-expansion/local \
  --manifest data/wildchat-expansion/manifest.json
```

If you already have the upstream Parquet files, add `--shard-dir PATH`.

## Blind Korean verdicts

All ten Korean replies received a separate whole-answer verdict before running the v4 evaluation. Two independent Codex annotation passes agreed on nine replies. For `wildchat-bd6c4adafd095b368eb7f44449793060` the first pass returned neutral and the second positive. The evaluation uses the first pass as frozen, with three positive, six neutral and one unresolved reply. This sample contains no reference negatives. [Frozen reference verdicts](verdict-reviews-ko.json)

```bash
mkdir -p artifacts
python data/wildchat-pilot/prepare_verdict_reviews.py \
  --annotations data/wildchat-expansion/verdict-reviews-ko.json \
  data/wildchat-expansion/local/conversations.jsonl > artifacts/verdict-wildchat-expansion-ko.jsonl
senti-lens evaluate artifacts/verdict-wildchat-expansion-ko.jsonl --long-input
```

## Attribution and terms

Allen Institute for AI distributes the WildChat database under ODC-By 1.0. Individual turns may carry separate rights. The repository provides row coordinates and provenance for restoration. [Dataset card](https://huggingface.co/datasets/allenai/WildChat-1M) · [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)
