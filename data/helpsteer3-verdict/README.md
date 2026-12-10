# Korean whole-answer verdicts on HelpSteer3

This sample contains 78 replies to 39 Korean questions from NVIDIA's HelpSteer3-Preference dataset. For each question, two models generated one reply each. Both replies have the same SentiLens `group_id` and a different `observation_id`. This makes it possible to measure differences in label proportions for a fixed question. [Pinned HelpSteer3 dataset card](https://huggingface.co/datasets/nvidia/HelpSteer3/blob/f6d145777bcbde96137596340fab89793acd1031/README.md)

## What the labels mean

Codex assigned a SentiLens verdict to each answer in a single review pass. The upstream preference scores measure which reply a reviewer preferred. The SentiLens labels describe the answer writer's judgment about the target in the question. The subset historically named `train` emphasizes explanations, translations, procedures, and comparisons without an overall preference. For content-generation requests, the reviewer labeled an opinion when the writer made an independent judgment. A reply that lacked the source text needed to identify the target could receive `needs_review`.

| SentiLens split | Question groups | Replies | Neutral | Positive | Negative | Needs review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 22 | 44 | 40 | 4 | 0 | 0 |
| Development | 9 | 18 | 9 | 8 | 0 | 1 |
| Test | 8 | 16 | 11 | 3 | 0 | 2 |

The manifest records source rows, SHA-256 checksums, split assignments, and the two reviewed labels per question. Each prompt belongs to one split. [Selection and labels](manifest.json)

## Restore the data

Install SentiLens and run the commands from the repository root. Download the two pinned upstream files or place existing copies at the same paths. The preparation script verifies both checksums, checks for duplicate normalized questions, and writes the three JSONL files to a new output directory. Reuse that directory on subsequent runs. [Installation](../../README.md#installation)

```bash
mkdir -p artifacts/helpsteer3-verdict-source
revision=f6d145777bcbde96137596340fab89793acd1031
base="https://huggingface.co/datasets/nvidia/HelpSteer3/resolve/$revision/preference"
curl -fL "$base/train.jsonl.gz" -o artifacts/helpsteer3-verdict-source/train.jsonl.gz
curl -fL "$base/validation.jsonl.gz" -o artifacts/helpsteer3-verdict-source/validation.jsonl.gz
python data/helpsteer3-verdict/prepare.py \
  artifacts/helpsteer3-verdict-source artifacts/helpsteer3-verdict-reviewed
```

## Evaluate the rules

Run from the repository root after restoration. The historical split names in the manifest preserve the source row selection. SentiLens accepts the test file directly.

```bash
senti-lens evaluate artifacts/helpsteer3-verdict-reviewed/test.jsonl --long-input
```

There are 16 replies to eight questions in this split. Two replies have a `needs_review` status and 14 have sentiment labels. There are no reference negatives, so three-class Macro F1 is undefined. Compare `classified` and `gold_classified` when interpreting query-group errors. The verdict annotations come from one Codex review pass. [Metric definitions](../../README.md#read-an-evaluation-report)

The earlier checkpoint-based experiment and its training commands remain available at the original revision. [Historical experiment](https://github.com/sunlee334/senti-lens/blob/47e7d5e2021e0c35a8772c7c18d42b962adab4c1/data/helpsteer3-verdict/README.md)

## Attribution and terms

NVIDIA distributes HelpSteer3 under CC BY 4.0. The source archives stay local. SentiLens supplies the row selection, split assignments, and added verdict annotations. [HelpSteer3 dataset card](https://huggingface.co/datasets/nvidia/HelpSteer3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
