# WildChat pilot for sentiment annotation

The pilot contains 80 recorded conversations, 20 each in English, Korean, Arabic, and Thai. Each pair consists of the first user question and GPT's first reply. The pilot preserves the original wording, including mistakes, so reviewers can annotate the user's sentiment and the answer writer's opinions independently. A separate set of verdict annotations covers 25 Korean replies from the pilot and reserve. [WildChat dataset card](https://huggingface.co/datasets/allenai/WildChat-1M)

## Restore the pilot

Run the following command from the repository root. It uses `uv` to run the script with its declared PyArrow dependency. The script downloads the pinned Parquet shards one at a time, checks their hashes, and verifies the extracted corpus. Use a new destination directory to protect existing reviews. If you have the source shards, add `--shard-dir PATH`.

```bash
uv run data/wildchat-pilot/restore.py data/wildchat-pilot/local
```

| File under `data/wildchat-pilot/` | Contents |
| --- | --- |
| `local/pilot.jsonl` | All 80 unannotated pairs, ready for `senti_lens.load_jsonl` |
| `local/reviewer-a.jsonl`, `local/reviewer-b.jsonl` | The same 20 pairs (five per language) in a different order for each reviewer |
| [manifest.json](manifest.json) | Source revision, shard hashes, filenames, zero-based row numbers, turn IDs, model names, review sample IDs, and corpus checksum |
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

Train the mixed checkpoint using the HelpSteer3 guide, then run the command below. It writes the status counts, per-class metrics, and per-group label shares to a local JSON file. [Mixed-checkpoint training](../helpsteer3-verdict/README.md#train-and-evaluate-the-mixed-checkpoint)

```bash
senti-lens evaluate artifacts/answer-verdict-mixed.pt artifacts/verdict-wildchat-ko.jsonl \
  --long-input > artifacts/verdict-wildchat-report.json
```

| Metric on 25 replies | v2 synthetic baseline | v3 mixed checkpoint |
| --- | ---: | ---: |
| Classified replies, model / reviewer | 22 / 23 | 25 / 23 |
| Three-class Macro F1 | 0.393 | 0.496 |
| Positive-negative reversals | 0 | 0 |
| Abstention rate | 12.0% | 0.0% |

For the v2 baseline, 17 cases used long-input processing. The following historical class breakdown uses 22 model-classified and 23 reviewer-classified answers as the respective denominators.

| v2 label | Precision | Recall | Model share | Reviewer share | Difference (percentage points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive | 0.188 | 1.000 | 72.7% | 13.0% | +59.7 |
| Neutral | 0.800 | 0.235 | 22.7% | 73.9% | −51.2 |
| Negative | 1.000 | 0.333 | 4.5% | 13.0% | −8.5 |

The v2 baseline labeled a calendar-making procedure and an evenly balanced comparison positive. It labeled a judgment about the difficulty of a singing technique neutral. Its Macro F1 increased from 0.324 on v1 to 0.393 on v2, while positive share error rose from +37.0 to +59.7 percentage points. In v3, neutral recall reached 94.1% and the positive share error was −1.0 point. All three reference negatives became neutral. [v3 training and results](../helpsteer3-verdict/README.md#held-out-results)

## Pilot selection

On December 9, 2026, the selection examined shards 0, 1, 2, 3, 4, 7, 10, and 13 of the 14 files in revision `f12f35c1a0a6084770f68fa40a6167d36b1984e1`. Each selected pair has user and assistant roles in that order and matching source language tags for both turns. The selection excluded conversations and turns flagged as toxic or redacted. The extracted files contain the text and identifiers needed for the review. They omit IP hashes, location, and HTTP headers.

Candidate questions contained 5 to 600 characters and answers contained 4 to 3,600. Pattern filters excluded some contact information. English, Korean, and Arabic used topic keywords such as education, travel, culture, and technology. Thai used a wider pool due to the small number of candidates. Candidates were examined in SHA-256 order using the prefix `sentilens-wildchat-pilot-v1/` and the conversation hash. Selection sought a mix of ordinary questions, recommendations, comparisons, and factual replies while avoiding duplicates and close variants. All 80 group IDs and all 80 question texts are distinct. Spelling, spaces, and line breaks match the source.

Per language, the pilot includes eight pairs at or below 384 combined code points and twelve above. The first independent review packet takes two short pairs and three long pairs per language in hash order with the prefix `blind1/`. The pilot's 60% over-limit share follows directly from these quotas.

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

## Long-input observations

The default seed-17 checkpoint trained on 104 authored examples processed eight pilot pairs per language within its 384-character limit. All 32 returned empty opinion lists. The other twelve pairs per language exceeded the limit. Reference opinion records would be needed to determine how many opinions the model missed.

With long-input mode enabled, the same checkpoint processed all 80 pilot pairs and 40 development pairs. Across these 120 pairs, 36 fit the default limit, 95 fit within 1,536 code points, and the longest had 3,848. For the 84 over-limit pairs, a comparison temporarily raised the dense scorer's length limit. The tiled scorer produced the same query sentiments, opinion ordering, spans, and polarity. The 36 shorter inputs also matched the original outputs. [Development sample](../wildchat-expansion/README.md)

| Language | Conversations | Processed by default | Processed with long input | Answers with predicted opinions | Predicted opinion records |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 30 | 9 | 30 | 19 | 3,888 |
| Korean | 30 | 9 | 30 | 7 | 492 |
| Arabic | 30 | 8 | 30 | 13 | 1,398 |
| Thai | 30 | 10 | 30 | 0 | 0 |

One English answer produced 1,264 records. Determining how many were spurious, or which Thai opinions were missed, requires annotated source spans. An overlap check against IssueBench's 500 human-labeled English AI replies found no exact question or answer matches. IssueBench labels the stance taken in a requested piece of writing. Its annotations provide no target, aspect, or evidence offsets for this extraction task. [Pinned IssueBench annotations](https://github.com/paul-rottger/issuebench/blob/64d01a71c711f324d5acde7553cc250fc4a0be39/3_experiments/1_stance_classifier_evaluation/stance_annotations.csv)

## Compare two independent annotation packets

Each reviewer works on their own copy. Enter `query_sentiment` for a decided label. Use `query_review: "tie"` and an empty label for a reviewed tie. Leaving both fields unset means review status is unknown. Record `answer_evaluations: []` only after checking the entire answer and finding no opinions. Annotate long answers against the full original text. [Annotation rules and offset conventions](../../README.md#annotate-your-own-data)

```bash
python data/wildchat-pilot/compare_reviews.py \
  data/wildchat-pilot/local/reviewer-a.jsonl data/wildchat-pilot/local/reviewer-b.jsonl
```

The comparison verifies text, language, and group against the source pilot and rejects a repeated group in either packet. It reports overall and per-language results.

- `query.coverage_a` and `coverage_b` count labels, ties, and unknowns per reviewer. Sentiment agreement uses only questions with labels from both reviewers. Two ties count toward `both_reviewed` and `both_tied`. A tie paired with a label adds a `query_review` item to `adjudication_groups`.
- `answer.exact_record_f1` compares opinion records on jointly reviewed answers. Two empty lists count as a jointly reviewed answer without contributing any records to F1. A zero denominator yields `null`.
- `metadata` reports coverage and agreement for `query_holder`, `answer_kind`, and `query_only_target`. A submitted `false` counts as a value. Conflicting submitted values appear in `adjudication_groups` with the group and field names.
- `confirmation_groups` lists a field and the missing reviewer when only one reviewer submitted the annotation. Such fields do not count as disagreements. Fields omitted by both reviewers are absent from this list.

## Attribution and terms

WildChat is the work of Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, and Yuntian Deng. The database uses the ODC Attribution License 1.0. Individual conversations may carry separate rights. The repository provides identifiers and restoration instructions for working with the source text locally. [Pinned WildChat dataset](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1) · [WildChat paper](https://arxiv.org/abs/2405.01470) · [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)
