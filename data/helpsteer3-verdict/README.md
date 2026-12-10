# Korean whole-answer verdicts on HelpSteer3

This sample contains 78 replies to 39 Korean questions from NVIDIA's HelpSteer3-Preference dataset. For each question, two models generated one reply each. Both replies have the same SentiLens `group_id` and a different `observation_id`. This makes it possible to measure differences in label proportions for a fixed question. [Pinned HelpSteer3 dataset card](https://huggingface.co/datasets/nvidia/HelpSteer3/blob/f6d145777bcbde96137596340fab89793acd1031/README.md)

## What the labels mean

Codex assigned a SentiLens verdict to each answer in a single review pass. The upstream preference scores measure which reply a reviewer preferred. The SentiLens labels describe the answer writer's judgment about the target in the question. The training sample emphasizes explanations, translations, procedures, and comparisons without an overall preference. For content-generation requests, the reviewer labeled an opinion when the writer made an independent judgment. A reply that lacked the source text needed to identify the target could receive `needs_review`.

| SentiLens split | Question groups | Replies | Neutral | Positive | Negative | Needs review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 22 | 44 | 40 | 4 | 0 | 0 |
| Development (threshold selection) | 9 | 18 | 9 | 8 | 0 | 1 |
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

## Train and evaluate the mixed checkpoint

Combine 148 authored training examples with the 44 real training replies. The 8 authored development examples supply all three sentiment labels for calibration alongside the 18 real development replies. Audit the splits before training.

```bash
cat examples/verdict-train.jsonl artifacts/helpsteer3-verdict-reviewed/train.jsonl > artifacts/verdict-mixed-train.jsonl
cat examples/verdict-dev.jsonl artifacts/helpsteer3-verdict-reviewed/dev.jsonl > artifacts/verdict-mixed-dev.jsonl
python examples/check_splits.py train=artifacts/verdict-mixed-train.jsonl \
  dev=artifacts/verdict-mixed-dev.jsonl test=artifacts/helpsteer3-verdict-reviewed/test.jsonl \
  synthetic_test=examples/verdict-test.jsonl
senti-lens train artifacts/verdict-mixed-train.jsonl artifacts/answer-verdict-mixed.pt \
  --verdict-validation artifacts/verdict-mixed-dev.jsonl \
  --epochs 24 --max-chars 1536 --hangul-jamo --seed 17
senti-lens evaluate artifacts/answer-verdict-mixed.pt artifacts/helpsteer3-verdict-reviewed/test.jsonl \
  --long-input > artifacts/verdict-helpsteer3-report.json
senti-lens evaluate artifacts/answer-verdict-mixed.pt examples/verdict-test.jsonl \
  --long-input > artifacts/verdict-mixed-synthetic-report.json
```

The selected confidence threshold was 0.65 on the separate 26-row development set. To score the same checkpoint on recorded GPT replies, restore the WildChat review file and follow the evaluation command there. [WildChat verdict evaluation](../wildchat-pilot/README.md#korean-whole-answer-verdicts)

## Held-out results

The v2 baseline used only synthetic training data. The v3 mixed checkpoint uses the training command above. Both the training data and model family changed between runs.

| Sample | Metric | v2 baseline | v3 mixed |
| --- | --- | ---: | ---: |
| WildChat, 25 replies | Three-class Macro F1 | 0.393 | 0.496 |
| WildChat | Neutral recall | 23.5% | 94.1% |
| WildChat | Positive share error (percentage points) | +59.7 | −1.0 |
| WildChat | Negative recall | 33.3% | 0.0% |
| WildChat | Model-classified replies (23 classified by reviewer) | 22 | 25 |
| HelpSteer3, 16 replies | Neutral recall | 0.0% | 100.0% |
| HelpSteer3 | Mean absolute per-group label share error (percentage points) | 52.4 | 14.3 |

For each question group, compute label shares using each side's own classified-answer count. Average the absolute errors for the three labels, then average the group scores with equal weight. Seven of the eight HelpSteer3 test groups had at least one classified answer on both sides.

The v3 model labeled all 16 HelpSteer3 replies neutral. It missed three positive replies and two reviewed as needing clarification. There were no reference negatives, so three-class Macro F1 is `null`. On WildChat it labeled all three reference negatives neutral. Both external samples have one-pass Codex labels and small class counts. [Metric definitions](../../README.md#read-an-evaluation-report)

## Attribution and terms

NVIDIA distributes HelpSteer3 under CC BY 4.0. The source archives stay local. SentiLens supplies the row selection, split assignments, and added verdict annotations. [HelpSteer3 dataset card](https://huggingface.co/datasets/nvidia/HelpSteer3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
