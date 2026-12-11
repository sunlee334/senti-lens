# WildChat pilot for sentiment annotation

The pilot contains 80 recorded conversations, 20 each in English, Korean, Arabic, and Thai. Each pair consists of the first user question and GPT's first reply. The pilot preserves the original wording, including mistakes, for whole-answer stance annotation. A separate set of verdict annotations covers 25 Korean replies from the pilot and reserve. [WildChat dataset card](https://huggingface.co/datasets/allenai/WildChat-1M)

## Restore the pilot

Run the following command from the repository root. It uses `uv` to run the script with its declared PyArrow dependency. The script downloads the pinned Parquet shards one at a time, checks their hashes, and verifies the extracted corpus. Use a new destination directory to protect existing reviews. If you have the source shards, add `--shard-dir PATH`.

```bash
uv run data/wildchat-pilot/restore.py data/wildchat-pilot/local
```

| File under `data/wildchat-pilot/` | Contents |
| --- | --- |
| `local/pilot.jsonl` | All 80 unannotated pairs, ready for `senti_lens.load_jsonl` |
| [manifest.json](manifest.json) | Source revision, shard hashes, filenames, zero-based row numbers, turn IDs, model names, and corpus checksum |
| [verdict-reviews-ko.json](verdict-reviews-ko.json) | Separate whole-answer annotations, keyed by conversation group |

## Korean whole-answer verdicts

This evaluation uses the 20 Korean pilot pairs and the five Korean reserve pairs. Each has a different question and a recorded GPT-family reply. Codex assigned the reference verdicts in one pass before inspecting the verdict model's predictions. The sample has neither independent human adjudication nor repeated replies from multiple platforms for the same question. For a paired-answer evaluation, see the HelpSteer3 guide. [Reserve selection](../wildchat-reserve/README.md) · [Paired Korean model replies](../helpsteer3-verdict/README.md)

After restoring the pilot, restore the reserve and join both files to the annotations. Skip a restoration step if you already have the corresponding verified directory.

```bash
mkdir -p artifacts
uv run data/wildchat-pilot/restore.py data/wildchat-reserve/local \
  --manifest data/wildchat-reserve/manifest.json
python data/wildchat-pilot/prepare_verdict_reviews.py \
  data/wildchat-pilot/local/pilot.jsonl data/wildchat-reserve/local/conversations.jsonl \
  > artifacts/verdict-wildchat-ko.jsonl
```

Evaluate the installed rules directly on the restored and annotated replies.

```bash
senti-lens evaluate artifacts/verdict-wildchat-ko.jsonl --long-input > artifacts/verdict-wildchat-report.json
```

The 25 replies have 23 reference sentiment labels and two reference review statuses. Each question has one reply. This sample does not measure variation across replies to the same question. [Verdict evaluation and metric definitions](../../docs/answer-verdict-reliability.md) · [Historical v2 and v3 results](https://github.com/sunlee334/senti-lens/blob/47e7d5e2021e0c35a8772c7c18d42b962adab4c1/data/wildchat-pilot/README.md)

## Pilot selection

On December 9, 2026, the selection examined shards 0, 1, 2, 3, 4, 7, 10, and 13 of the 14 files in revision `f12f35c1a0a6084770f68fa40a6167d36b1984e1`. Each selected pair has user and assistant roles in that order and matching source language tags for both turns. The selection excluded conversations and turns flagged as toxic or redacted. The extracted files contain the text and identifiers needed for the review. They omit IP hashes, location, and HTTP headers.

Candidate questions contained 5 to 600 characters and answers contained 4 to 3,600. Pattern filters excluded some contact information. English, Korean, and Arabic used topic keywords such as education, travel, culture, and technology. Thai used a wider pool due to the small number of candidates. Candidates were examined in SHA-256 order using the prefix `sentilens-wildchat-pilot-v1/` and the conversation hash. Selection sought a mix of ordinary questions, recommendations, comparisons, and factual replies while avoiding duplicates and close variants. All 80 group IDs and all 80 question texts are distinct. Spelling, spaces, and line breaks match the source.

Per language, the pilot includes eight pairs at or below 384 combined code points and twelve above. The pilot's 60% over-limit share follows directly from these quotas.

| Language | Pairs with replies | Median query length (range) | Queries over 384 | Pairs over 384 |
| --- | ---: | ---: | ---: | ---: |
| English | 20 | 90.5 (41 to 561) | 2 | 12 |
| Korean | 20 | 35 (5 to 102) | 0 | 12 |
| Arabic | 20 | 40 (14 to 117) | 0 | 12 |
| Thai | 20 | 23.5 (5 to 132) | 0 | 12 |

### Lengths in the source pool

Before topic and length selection, the eight shards contained 478,851 conversations. For each eligible nonblank first question, the count below pairs it with the next assistant reply if both language tags match. Within a language, the first pair in shard and row order represents questions that match after NFKC normalization, case folding, and whitespace normalization. Lengths use the original strings.

| First-turn language | First questions including duplicates | Distinct questions with same-language replies | Pairs over 384 code points |
| --- | ---: | ---: | ---: |
| English | 250,600 | 197,355 | 181,743 (92.1%) |
| Korean | 1,054 | 841 | 590 (70.2%) |
| Arabic | 6,564 | 5,479 | 4,303 (78.5%) |
| Thai | 69 | 47 | 32 (68.1%) |

All counted first questions in these four languages had an assistant turn immediately afterward. The sample does not estimate missing-answer or mixed-language traffic in another service. The Thai length estimate is based on 47 distinct questions.

## Attribution and terms

WildChat is the work of Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, and Yuntian Deng. The database uses the ODC Attribution License 1.0. Individual conversations may carry separate rights. The repository provides identifiers and restoration instructions for working with the source text locally. [Pinned WildChat dataset](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1) · [WildChat paper](https://arxiv.org/abs/2405.01470) · [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)
