# SentiLens

SentiLens is a Python library and command-line tool for analyzing a question and an optional answer. It can measure the question writer's sentiment, extract opinions about specific targets in the answer, and assign one sentiment label to the answer as a whole. Each call uses the text you supply. You can use it on human replies, model outputs, or repeated answers to the same question.

| Output | What it tells you | Example use |
| --- | --- | --- |
| `query_sentiment` | The sentiment the question writer expresses | Distinguish a complaint from a neutral request |
| `answer_evaluations` | Which targets and aspects the answer writer evaluates, with the wording that supports each opinion | Find praise for a lamp's brightness and criticism of its price in the same reply |
| `answer_verdict` | One overall judgment about the target and use named in the question | Count how many answers recommend a product for a particular use |

The repository includes training code, annotated JSONL examples, and evaluation tools. Train a checkpoint locally or load one trained by a collaborator. The bundled query and extraction examples cover English, Korean, Arabic, and Thai. The whole-answer examples and reported verdict evaluations focus on Korean. On 25 real Korean WildChat replies, the example mixed-data model missed all three reviewed negative answers. [Evaluation results and limitations](#evaluation-results-and-limitations)

[Installation](#installation) · [Quickstart](#quickstart) · [Python API](#python-api) · [Verdict reference](#whole-answer-verdict-reference) · [Training data](#annotate-your-own-data) · [Evaluation](#read-an-evaluation-report) · [Public datasets](#public-datasets) · [Contributing](#contributing)

## Installation

Use Python 3.10 or later. Installing the project also installs PyTorch 2.6 or later. Run these commands in a macOS or Linux shell. On Windows, activate the virtual environment in PowerShell with `.\.venv\Scripts\Activate.ps1`. The shell examples below use Bash syntax.

```bash
git clone https://github.com/sunlee334/senti-lens.git
cd senti-lens
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
senti-lens --help
```

Run the examples from the repository root to resolve the paths under `examples/`. Training and inference on the bundled examples run on CPU and work offline after installation. To install the library in another project, use the Git URL below. Replace `main` with a commit SHA to pin the installed version.

```bash
python -m pip install "senti-lens @ git+https://github.com/sunlee334/senti-lens.git@main"
```

## Quickstart

### Classify one answer in the context of two questions

Train a verdict checkpoint on the bundled Korean examples.

```bash
mkdir -p artifacts
senti-lens train examples/verdict-train.jsonl artifacts/answer-verdict.pt \
  --epochs 24 --max-chars 192 --hangul-jamo --seed 17
```

The answer below says “A has too little airflow, so I wouldn't recommend it for a living room. I recommend B instead.” Keep the answer fixed and change the question from “Is A suitable for a large living room?” to the same question about B.

```bash
answer='A는 풍량이 부족해 거실에는 권하지 않습니다. 대신 B를 추천합니다.'
senti-lens analyze artifacts/answer-verdict.pt 'A는 넓은 거실에 적합한가요?' \
  --answer "$answer" --answer-verdict-only
senti-lens analyze artifacts/answer-verdict.pt 'B는 넓은 거실에 적합한가요?' \
  --answer "$answer" --answer-verdict-only
```

With the training command above, the first call returns `negative` and the second returns `positive`. These fields from the second verdict show which part of the reply supports the label.

```json
{
  "status": "classified",
  "label": "positive",
  "evidence_spans": [
    {"source": "answer", "start": 26, "end": 38, "text": "대신 B를 추천합니다."}
  ],
  "reason": "model_prediction"
}
```

Evaluate the same checkpoint on the held-out examples, including long replies.

```bash
senti-lens evaluate artifacts/answer-verdict.pt examples/verdict-test.jsonl \
  --long-input > artifacts/verdict-report.json
```

### Analyze question sentiment and individual opinions

Train a second checkpoint with annotations for these two tasks. The first inference command takes a question alone. The second asks for each extracted opinion and its original character offsets.

```bash
mkdir -p artifacts
senti-lens train examples/train.jsonl artifacts/sentiment.pt --epochs 24 --seed 17
senti-lens analyze artifacts/sentiment.pt 'How is the lamp?'
senti-lens analyze artifacts/sentiment.pt 'How is the lamp?' \
  --answer 'The light is bright and steady, which I like.' --spans
senti-lens evaluate artifacts/sentiment.pt examples/eval.jsonl > artifacts/report.json
```

Training writes its progress to standard error. Inference and evaluation write JSON to standard output. Both examples create local checkpoint files. To train one checkpoint for all three tasks, include reviewed annotations for each task in the training file. Different rows can supervise different tasks.

## Python API

Load a checkpoint once and reuse the analyzer. Inference requires a nonblank question. Language tags are part of the training and evaluation format. You can omit them at inference time.

```python
from senti_lens import Analyzer

model = Analyzer.load("artifacts/answer-verdict.pt")
query = "B는 넓은 거실에 적합한가요?"
answer = "A는 풍량이 부족해 거실에는 권하지 않습니다. 대신 B를 추천합니다."

verdict = model.predict_answer_verdict(query, answer, long_input=True)
if verdict["status"] == "classified":
    print(verdict["label"])
else:
    print(verdict["status"], verdict["reason"])

for span in verdict["evidence_spans"]:
    assert answer[span["start"]:span["end"]] == span["text"]

combined = model.analyze(query, answer, include_answer_verdict=True)
assert combined["answer_verdict"] == verdict
```

`predict_answer_verdict` returns the verdict object directly. The CLI wraps that object under `"answer_verdict"` even with `--answer-verdict-only`. Use `analyze(..., include_answer_verdict=True)` or CLI `--answer-verdict` to request all available outputs. With the verdict-only checkpoint above, the two untrained tasks return `None` in the combined result.

```python
from senti_lens import Analyzer

model = Analyzer.load("artifacts/sentiment.pt")
result = model.analyze(
    "How is the lamp?",
    "The light is bright and steady, which I like.",
    include_spans=True,
)
print(result["query_sentiment"])
for opinion in result["answer_evaluations"]:
    print(opinion["target"], opinion["aspect"], opinion["sentiment"], opinion["evidence"])

assert model.analyze("هل تنصح بهذا المصباح؟")["answer_evaluations"] is None
```

`analyze(query, answer)` returns the original two fields by default. For a missing or blank answer, `answer_evaluations` is `None` (JSON `null`). An empty list for a supplied answer means the extractor found zero opinions. The answer can still contain a recommendation the extractor missed. The verdict classifier learns directly from reviewed answer labels and makes its own prediction.

You can also train, save, and score models in Python. This example uses one PyTorch CPU thread to match the CLI.

```python
import torch

from senti_lens import evaluate, load_jsonl, train

torch.set_num_threads(1)
model = train(
    load_jsonl("examples/verdict-train.jsonl"),
    epochs=24,
    max_chars=192,
    hangul_jamo=True,
    seed=17,
    verdict_validation=load_jsonl("examples/verdict-dev.jsonl"),
)
model.save("artifacts/calibrated-verdict.pt")
scores = evaluate(model, load_jsonl("examples/verdict-test.jsonl"), long_input=True)
print(scores["answer_verdict"]["confidence_threshold"])
print(scores["answer_verdict"]["macro_f1"])
```

## Whole-answer verdict reference

Use the question to identify the target and its intended use. Review the answer writer's judgment across the full answer. A quoted complaint can precede the writer's own recommendation. A suggestion to buy an alternative can support a negative verdict about the item the user asked about.

| Status | Label | Meaning | Reason |
| --- | --- | --- | --- |
| `classified` | `positive` | The writer praises or recommends the target for the requested use. | `model_prediction` |
| `classified` | `negative` | The writer criticizes the target or considers it unsuitable. | `model_prediction` |
| `classified` | `neutral` | The writer gives facts, specifications, instructions, or a comparison with no overall preference. | `model_prediction` |
| `needs_review` | `null` | The model predicts insufficient context, or its best sentiment score falls below the checkpoint threshold. | `insufficient_context` or `low_confidence` |
| `unavailable` | `null` | The answer is absent, empty, or whitespace only. | `missing_answer` |
| `unsupported` | `null` | The checkpoint has no whole-answer classifier. | `checkpoint_has_no_answer_verdict` |
| `failed` | `null` | The input exceeded the configured limit, memory allocation failed, or the model produced nonfinite scores. | `input_too_long`, `out_of_memory`, or `non_finite_scores` |

Each result includes `model_version`, a model family and checkpoint digest, or `null` for a checkpoint without verdict support. The loader accepts checkpoint formats 1, 2, and 3 and verdict families `answer-verdict-v1`, `answer-verdict-v2`, and `answer-verdict-v3`. On a legacy checkpoint, a supplied answer returns `unsupported` when you request a verdict. A missing answer returns `unavailable` first. The checkpoint also records the vocabulary, weights, configuration, and training groups.

`evidence_spans` contains up to three passages from the answer. A passage can include an adjacent condition that restricts the recommendation. The model selects passages at sentence granularity, so the evidence can include other wording in the same sentence. Offsets are zero-based Unicode code points. The end is exclusive. Slice the original Python string as `answer[start:end]`, before any translation or normalization. An unclassified answer can have an empty evidence list.

### Long inputs and failures

`input_chars` counts code points in the question and nonblank answer together. `max_chars` is the checkpoint limit (384 by default, 192 in the verdict quickstart). The default verdict call returns `failed` with `input_too_long` when the input exceeds this limit. Set `long_input=True` or pass `--long-input` to process the full input. `long_input_used` is true when the verdict attempts to process an over-limit input in this mode.

The verdict classifier pools evidence across the full answer. Use the verdict-only entry point when you do not need opinion extraction. Long-input extraction scores span candidates in tiles of at most `min(256, max_chars)` per side. It can link a target and evidence in distant passages, but its scoring time still grows quadratically with input length. Training checks the configured length limit. Set `--max-chars` to cover your reviewed training inputs.

The default two-field API raises `ValueError` for over-limit input or when a checkpoint without extraction training receives a nonblank answer. In a combined verdict request, tasks that could not run can return `null`. If an allocation failure interrupts those tasks, `analysis_failures` identifies them with `out_of_memory`. Check each task's status before counting results.

## Annotate your own data

Use UTF-8 JSONL with one JSON object on each line. The following three lines illustrate different annotations. The first supervises only the whole-answer verdict. The second links an opinion in the answer to a target named in the question. The third records a question without an answer.

```jsonl
{"group_id":"filter-care","observation_id":"first-reply","query_language":"en","answer_language":"en","query":"How do I replace the filter?","answer":"Turn off the fan.","answer_verdict":{"status":"classified","label":"neutral","evidence_spans":[{"source":"answer","start":0,"end":17}]}}
{"group_id":"sample-a","query_language":"en","answer_language":"en","query":"A?","answer":"Quite good.","query_sentiment":"neutral","answer_evaluations":[{"target":{"source":"query","start":0,"end":1},"aspect":null,"evidence":{"source":"answer","start":0,"end":10},"sentiment":"positive"}]}
{"group_id":"missing-reply","query_language":"en","query":"I love it. Is it in stock?","query_sentiment":"positive","answer_verdict":{"status":"unavailable","label":null}}
```

| Field | Annotation rule |
| --- | --- |
| `group_id`, `query`, `query_language` | Required. Use a stable, nonblank group ID and the original nonblank question. Supported language tags are `en`, `ko`, `ar`, `th`, and `mixed`. |
| `answer`, `answer_language` | Include the language whenever the answer has text. Omit both fields or use `null` when the answer is missing. |
| `observation_id` | Optional ID within a group. Give separate runs distinct IDs, even when they produce identical text. |
| `query_sentiment` | Record the question writer's `positive`, `neutral`, or `negative` sentiment. If the reviewer finds a tie, use `"query_review":"tie"` and omit the label. |
| `answer_evaluations` | Submit a list after reviewing the whole answer. Each record requires `target`, `aspect`, `evidence`, and `sentiment`. Use `[]` for a reviewed answer with zero opinions. Omit the field for a present but unreviewed answer. |
| `answer_verdict` | Use `classified` and a sentiment label, `needs_review` and `null` for insufficient context, or `unavailable` and `null` for a missing answer. Omit the field or use `null` until reviewed. |
| `answer_verdict.evidence_spans` | Optional list of `source`, `start`, and `end` objects. Use `answer` as the source. Prediction fields such as `text`, `reason`, and `model_version` are output only. |

For **question sentiment**, count the question writer's own emotion or opinion. If they only quote someone else's view, use neutral. For mixed feelings, label the prevailing sentiment. A reviewed tie contributes no query label to training or evaluation. Other reviewed tasks on the row can still contribute.

For **individual opinions**, annotate evaluations the writer makes or explicitly endorses. Keep negation, conditions, and the direction of comparisons in the evidence. Mark the smallest continuous phrase that preserves the meaning, excluding a plain terminal period. Targets and aspects can use a span in the question or answer, or `null` when implicit. Evidence always comes from the answer. An overall judgment can have a target and a null aspect. Multiple targets can share the same wording and have different sentiments. The whole-answer verdict still counts once per observation.

Optional metadata supports more specific evaluation. Set `query_holder` to `self`, `other`, or `both`. Set `answer_kind` to `factual_only` with a reviewed empty opinion list. Set `query_only_target` to `true` when at least one reviewed target is named only in the question, or `false` when none is. Omitting a field excludes the row from the corresponding diagnostic subset.

Training requires at least one reviewed query sentiment or reviewed verdict for a nonblank answer. Verdict-only data is sufficient. To train the extractor, supply reviewed opinion lists as well. Unreviewed verdicts and missing answers contribute no verdict training label.

### Group related observations before splitting

Keep repeated runs, answers from different sources, translations, and close paraphrases of a question in one `group_id`. Assign the entire group to train, development, or test. For partial annotations of one observation, use the same ID, or omit it throughout and use the same group and exact texts. The loader merges complementary annotations and rejects duplicates and conflicting labels.

```bash
python examples/check_splits.py train=examples/verdict-train.jsonl \
  dev=examples/verdict-dev.jsonl test=examples/verdict-test.jsonl
```

The audit checks group IDs, normalized queries, and normalized query-answer pairs. It exits with status 1 on overlap. Normalization uses NFKC, case folding, and whitespace collapse. Assign semantic variants and translations during data preparation. The evaluator rejects training groups and, for verdict checkpoints, known training-query fingerprints and calibration data.

### Select a confidence threshold

Pass `--verdict-validation DEV.jsonl` to `train`, or use the `verdict_validation` Python argument. Use a separate development split with reviewed examples of all three sentiment labels. Training tests thresholds from 0.50 through 0.95 in steps of 0.05 and keeps the lowest threshold with the highest development Macro F1. The checkpoint stores the result. The default threshold is 0.50. Reserve a third split for final evaluation.

## CLI reference

| Command | Options |
| --- | --- |
| `senti-lens train DATA CHECKPOINT` | `--epochs 24`, `--hidden-size 48`, `--learning-rate 0.003`, `--max-chars 384`, `--seed 17`. Optional `--verdict-validation FILE`, `--contrastive-links`, `--char-dropout P`, and `--hangul-jamo`. |
| `senti-lens analyze CHECKPOINT QUERY` | `--answer TEXT` supplies the answer. `--spans` adds source offsets to each extracted opinion. `--answer-verdict` requests a combined result. `--answer-verdict-only` runs only the verdict classifier. Choose at most one verdict flag. |
| `senti-lens evaluate CHECKPOINT DATA` | Scores the available tasks on held-out JSONL. Both `evaluate` and `analyze` accept `--long-input`. |

The CLI uses one CPU thread by default. Put a different thread count before the subcommand, as in `senti-lens --threads 4 train ...`. Use `senti-lens train --help` for the training arguments.

## Read an evaluation report

The top-level `answer_verdict` section reports totals and the same metrics by language and question group. Start with `total_answers`, `classified`, and `gold_classified` before interpreting the label ratios.

| Verdict field | Interpretation |
| --- | --- |
| `total_observations`, `total_answers` | All input observations, including missing replies, and all nonblank replies, respectively. `reviewed_observations` and `reviewed_answers` count their verdict-reviewed subsets. |
| `classified`, `gold_classified` | Counts of reviewed observations for which the model and the reviewer, respectively, assigned a sentiment label. |
| `labels`, `macro_f1` | Per-class counts, precision, recall, and F1. Three-class Macro F1 is `null` if any sentiment has no reference examples. Abstaining on a classified reference loses recall for that class. |
| `polarity_reversals`, `abstention_rate` | Positive-to-negative and negative-to-positive errors and their total. The abstention rate divides predicted `needs_review` by reviewed nonblank answers. |
| `label_proportions` | Model share uses `classified` as its denominator. Reference share uses `gold_classified`. `difference_pp` is `100 * (predicted_ratio - gold_ratio)` percentage points. A zero denominator yields `null` for the corresponding ratio. |
| `evidence` | `samples` counts answers with annotated evidence. `exact_answers` counts exact matches of the span sets. `character_overlap` reports precision, recall, and F1 over covered code points, counting overlapping positions once per answer. |
| `status_counts`, `reason_counts`, `long_input_used` | How reviewed rows were handled, including abstentions, failures, unsupported verdicts, and attempts above the normal limit. `confidence_threshold` records the cutoff used. |

For example, the mixed checkpoint predicted positive on 3 of 25 classified WildChat answers (12.0%). The reviewer marked 3 of 23 classified answers positive (13.0%). The positive share error is −1.0 percentage point, even though the model and reviewer did not select all the same answers.

For query and opinion metrics, open `languages[language]`. `query.macro_f1` requires all three reference labels. `answer.inference` measures exact agreement on the target, aspect, evidence location, and sentiment together. `answer.gold_evidence` supplies the reference evidence offsets. `answer.gold_evidence_forced` also forces a link for each supplied passage if necessary. `answer.gold_links` supplies the complete target, aspect, and evidence links to isolate sentiment prediction.

`proposal_recall` measures how many reference spans reached the top 12 candidates and how many also passed the score threshold. Other extraction diagnostics cover targets named only in the question and false opinions on factual replies. Query-only checkpoints return `null` for extraction diagnostics. When scoring data with verdict reviews, `length_failures` and `memory_failures` record affected query or extraction tasks by language. Other tasks can still contribute to the report.

## Evaluation results and limitations

### Whole-answer verdicts in Korean

The synthetic checkpoint in the quickstart uses 148 authored training rows. The mixed checkpoint adds 44 real HelpSteer3 replies and uses 26 separate development rows to choose a threshold of 0.65. The external reference verdicts are a single annotation pass by Codex. Independent human agreement and performance on a representative production sample remain unmeasured. [Mixed-checkpoint training and evaluation](data/helpsteer3-verdict/README.md)

| Evaluation data | Checkpoint | Nonblank replies | Classified (model / reviewed) | Macro F1 | Positive-negative flips |
| --- | --- | ---: | ---: | ---: | ---: |
| Authored Korean regression set | Synthetic | 22 | 21 / 21 | 0.926 | 2 |
| Same regression set | Mixed | 22 | 19 / 21 | 0.833 | 0 |
| Recorded GPT replies in WildChat | Mixed | 25 | 25 / 23 | 0.496 | 0 |
| Model-generated HelpSteer3 replies to eight prompts | Mixed | 16 | 16 / 14 | Undefined | 0 |

The authored set has 23 observations, including one missing answer. The synthetic checkpoint matched all six introductory cases, four same-sentence identifier cases, and six long answers with the conclusion at the beginning, middle, or end. Its abstention rate was 4.5%. Evidence matched exactly on 13 of 14 annotated replies. It reversed a double-negative endorsement of a backup drive and a conditional recommendation against riding a bicycle on mountain trails.

On WildChat, the mixed checkpoint recovered 16 of 17 neutral replies and 0 of 3 negative replies. Each question has one reply in this sample. On HelpSteer3, the mixed checkpoint labeled all 16 replies neutral, including three reviewed positive replies and two that needed clarification. The set has no reviewed negative label, so three-class Macro F1 is undefined. Of the two external samples, HelpSteer3 provides multiple answers to each question. [WildChat sample and review method](data/wildchat-pilot/README.md#korean-whole-answer-verdicts)

### Query sentiment and opinion extraction

The authored multilingual splits contain 104 training rows (16 groups), 32 development rows (6 groups), and 36 final test rows (6 groups). Each language contributes nine test questions, six reviewed answers, and five reference opinions. The following final test uses the default 104-row model and seed 17. The majority baseline predicts the most common training label for each language. Cardiff uses the same question texts. [Pinned Cardiff XLM-T INT8 checkpoint](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/tree/3112e85dea04f0019bf01282916588e3c9dd9bc8)

| Language | Majority query Macro F1 | SentiLens query Macro F1 | Cardiff query Macro F1 | SentiLens exact opinion matches |
| --- | ---: | ---: | ---: | ---: |
| English | 0.238 | 0.859 | 0.741 | 0/5 |
| Korean | 0.238 | 0.556 | 0.896 | 0/5 |
| Arabic | 0.238 | 0.722 | 0.756 | 0/5 |
| Thai | 0.238 | 0.479 | 0.756 | 0/5 |

The extractor returned one opinion across the final test and matched none of the 20 complete records. Given the reference links, it predicted 7 of 20 sentiments correctly. Inspect extraction quality on reviewed answers from your own domain before using these outputs to count mentions.

```bash
senti-lens evaluate artifacts/sentiment.pt examples/test.jsonl > artifacts/final-report.json
python examples/compare_queries.py examples/train.jsonl examples/test.jsonl artifacts/sentiment.pt
```

To include Cardiff, install `onnxruntime tokenizers numpy` and download `config.json`, `tokenizer.json`, and `onnx/model_int8.onnx` from the pinned revision, preserving their paths. Append `--cardiff-dir /path/to/model` to the comparison command. With `--long-input`, the comparison scores all baselines on the same questions both models can process in full. Inspect `coverage` for exclusions. The pinned Cardiff checkpoint accepts up to 512 tokens including special tokens.

### Training options and model behavior

SentiLens learns a character vocabulary and a bidirectional GRU encoder from the supplied training data. Unseen characters share an unknown-character ID by default. The extractor proposes up to 12 positively scored candidates per role, then classifies links and their polarity. The separate verdict head combines query context, matching target regions, and learned sentence attention. In v3, identifier matching handles case, full-width forms, and compound names such as `AB-7`. Common numbered-list markers are omitted during verdict encoding. Returned offsets still refer to the original text.

The following development comparison used CPU, PyTorch 2.15.0, 24 epochs, and seeds 7, 17, and 41. The multilingual score averages the four language Macro F1 values within each seed and takes the median across seeds. All six settings produced zero exact matches for the 24 reference opinions on the development set.

| Training condition | Multilingual query score | Korean query Macro F1 (median) |
| --- | ---: | ---: |
| First 52 rows, defaults | 0.394 | 0.281 |
| All 104 rows, defaults | 0.588 | 0.886 |
| All rows, `--contrastive-links` | 0.538 | 0.622 |
| All rows, `--char-dropout 0.1` | 0.525 | 0.730 |
| All rows, `--hangul-jamo` | 0.597 | 0.822 |
| All rows, character dropout 0.1 and Hangul jamo | 0.651 | 0.719 |

`--contrastive-links` trains annotated links to outrank alternatives with one changed role. `--char-dropout` replaces some nonspace character IDs with the unknown ID during training. `--hangul-jamo` adds initial, medial, and final Hangul components at each syllable position. All three options are off by default. To repeat this table, train each configuration on `examples/train.jsonl` with each seed and score `examples/eval.jsonl`. Use the first 52 lines of the training file for the first row. With all 104 rows and seed 17, only 0 of 16 reference targets and 2 of 24 reference evidence spans passed the default proposal threshold.

## Public datasets

The guides below give the source revisions, selection rules, data terms, and restoration commands. The repository distributes examples, manifests, and preparation scripts. Restore upstream text locally when you need it.

| Guide | Sample | Purpose |
| --- | --- | --- |
| [HelpSteer3 verdict pairs](data/helpsteer3-verdict/README.md) | 78 Korean replies to 39 questions | Train, calibrate, and test verdicts with two model replies per question |
| [WildChat pilot](data/wildchat-pilot/README.md) | 20 question-answer pairs per language | Restore recorded conversations, prepare independent review packets, and evaluate a Korean verdict subset |
| [WildChat development sample](data/wildchat-expansion/README.md) | 10 additional pairs per language | Inspect model behavior on longer replies |
| [WildChat reserve](data/wildchat-reserve/README.md) | 5 additional pairs per language | Restore review candidates, including five Korean replies used in verdict evaluation |
| [EmoWOZ DialMAGE](data/emowoz-query/README.md) | 180 English training utterances and 464 development utterances | Evaluate question-writer sentiment with human annotations |
| [TyDi QA](data/tydi-query-only/README.md) | 10 questions per language | Exercise the question-only API on original questions without sentiment labels |

## Contributing

From the repository root, install the development dependencies and run the test suite.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The optional public-model comparison tests also use `onnxruntime`, `tokenizers`, and `numpy`. For changes to offsets, index mappings, or token limits, run `lake build` in the `lean/` directory using its pinned Lean toolchain. [Lean models](lean/Model)

| Area | Source |
| --- | --- |
| Public API, training, and checkpoint loading | [analyzer.py](src/senti_lens/analyzer.py) |
| Query and extraction network, whole-answer classifier | [model.py](src/senti_lens/model.py), [verdict.py](src/senti_lens/verdict.py) |
| JSONL validation, metrics, command-line interface | [data.py](src/senti_lens/data.py), [evaluation.py](src/senti_lens/evaluation.py), [cli.py](src/senti_lens/cli.py) |
| Behavior and regression cases | [Behavior specification](openspec/specs/sentiment-analysis/spec.md), [tests](tests) |

For a bug report, include a short reproducible input, the command or Python call, Python and PyTorch versions, and the expected and actual outputs. For verdict issues, include the checkpoint's `model_version` and the returned `status` and `reason`. [Open a GitHub issue](https://github.com/sunlee334/senti-lens/issues)

## License

The project code and the examples authored for this repository use the MIT License. Each external dataset has its own terms, documented in its guide above. [MIT License](LICENSE)
