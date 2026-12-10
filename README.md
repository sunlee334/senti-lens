# SentiLens

SentiLens is a Python library and CLI that analyzes a question and an optional answer using deterministic linguistic rules. Give it the same input and algorithm version and it returns the same result. The analyzer uses only the text in the current call. It runs offline with the Python standard library, including on a machine with no model weights or example datasets.

| Output | Question it answers |
| --- | --- |
| `query_sentiment` | What sentiment does the question writer express? |
| `answer_evaluations` | What opinions does the answer writer express, about which targets and aspects, and where? |
| `answer_verdict` | What is the answer writer's overall judgment about the target and intended use in this question? |

The verdict rules focus on Korean. The library also recognizes a limited set of English, Arabic, and Thai expressions. The rules are part of the source distribution. Adding reviewed JSONL changes the material you can evaluate. Changing predictions requires changing the algorithm.

[Quickstart](#quickstart) · [How decisions work](#how-decisions-work) · [Output reference](#output-reference) · [Evaluation](#read-an-evaluation-report) · [Migration from 0.1](#migration-from-01)

## Installation

Use Python 3.10 or later. Run the following from your checkout. A virtual environment is optional.

```bash
python -m pip install .
senti-lens --help
```

## Quickstart

The answer below says that the writer would avoid A for a living room and recommends B instead. Change the target in the question while keeping the reply fixed.

```python
from senti_lens import Analyzer

analyzer = Analyzer()
answer = "A는 풍량이 부족해 거실에는 권하지 않습니다. 대신 B를 추천합니다."
for target in ("A", "B"):
    query = f"{target}는 넓은 거실에 적합한가요?"
    verdict = analyzer.predict_answer_verdict(query, answer)
    print(target, verdict["status"], verdict["label"])
    for span in verdict["evidence_spans"]:
        assert answer[span["start"]:span["end"]] == span["text"]
```

Expected labels are `negative` for A and `positive` for B. To get the question sentiment and individual opinions as well, call `analyzer.analyze(query, answer, include_answer_verdict=True, include_spans=True)`. The default `analyze(query, answer)` retains the two-field response. A question alone is valid.

```bash
senti-lens analyze '이 이어폰은 회의용으로 어떤가요?' \
  --answer '회의용으로 이 이어폰을 추천합니다.' --answer-verdict --spans
senti-lens analyze 'B는 넓은 거실에 적합한가요?' \
  --answer 'A는 풍량이 부족해 거실에는 권하지 않습니다. 대신 B를 추천합니다.' --answer-verdict-only
senti-lens analyze 'How much does the lamp weigh?'
```

`--answer-verdict-only` prints `{"answer_verdict": ...}`. The Python method `predict_answer_verdict` returns the inner dictionary directly. All CLI results use JSON on standard output.

## How decisions work

SentiLens looks for authored opinions in source-local clauses. Its rules associate evaluative expressions with nearby target mentions, use contexts, and attribution cues. A statement that quotes a reviewer can carry a different sentiment from the writer's own conclusion. The decision uses the direction of the writer's recommendation and its applicability to the question. In a Korean comparison such as `A는 B보다 나은가요?`, the topic is A and B is the comparison reference. A direct conclusion can outweigh praise for an individual property, even when the writer omits the use in the conclusion. An explicit recommendation for the requested use takes precedence over a general recommendation. Equally ranked opposing judgments support a balanced verdict. In the absence of an applicable opinion, a separate rule looks for a factual statement, procedure, or balanced explanation. A quoted opinion alone leaves the writer’s judgment unresolved. A writer who declines to endorse someone else’s recommendation may still have no settled position. SentiLens returns `needs_review` in that case. A separate first-person judgment can settle the verdict.

A qualification can follow a recommendation. For example, `추천합니다. 단, 실내에서만 쓰는 경우에 한합니다.` recommends indoor use. A living room qualifies, outdoor use conflicts, and a reading question alone leaves the location open. The verdict citation includes the restriction. The rules use explicit relationships for known uses. Embedded uncertainty such as `좋은지는 모르겠습니다` and a courtesy closing such as `감사합니다` contribute no product opinion.

For example, a writer can report a complaint about the microphone, then recommend the headset for meetings. A factual description of how to replace the filter can instead support a neutral verdict. A request to identify the missing model calls for review. The rules can miss paraphrases, unfamiliar names, discourse across sentences, and unstated preferences. Returned evidence identifies the text used by the algorithm so a caller can inspect such decisions.

## Output reference

`query_sentiment` is one of `positive`, `neutral`, or `negative` for a successfully processed question. `answer_evaluations` is a list of records with `target`, `aspect`, `evidence`, and `sentiment`. Each recognized opinion has source wording as evidence. A target or aspect can be `null`. Set `include_spans=True` or pass `--spans` for the source, start, and end positions of each field. A missing answer yields `null` for the opinion list. A processed answer with no extracted opinion yields `[]`.

| Verdict status | Label | Interpretation |
| --- | --- | --- |
| `classified` | `positive` | The writer favors or recommends the target for the requested use. |
| `classified` | `negative` | The writer criticizes, rejects, or advises against the target for that use. |
| `classified` | `neutral` | The algorithm recognizes factual or procedural content, or a judgment with no overall preference. |
| `needs_review` | `null` | The rules cannot establish a sufficiently clear judgment for the question. |
| `unavailable` | `null` | The answer is absent, empty, or blank. |
| `failed` | `null` | The configured size limit or an allocation failure prevented processing. |

`reason` identifies the decision rule or failure. `model_version` carries the algorithm identifier, also exported as `senti_lens.ALGORITHM_VERSION`. This field retains its original name for consumers that record decision versions. Verdict evidence always refers to the original answer. Offsets are zero-based Unicode code points with an exclusive end. Use the original Python string for slicing. Normalizing whitespace or Unicode before slicing can change the positions.

Common decision reasons include `direct_recommendation`, `direct_rejection`, `author_assessment`, `balanced_assessment`, `factual_response`, and `procedural_response`. An unresolved decision returns `insufficient_context`. A missing answer returns `missing_answer`.

### Long inputs

`Analyzer(max_chars=384)` sets the default short-input limit. The CLI equivalent is `--max-chars 384`. `input_chars` counts the question and nonblank answer together. A verdict beyond the limit returns `failed` with `reason="input_too_long"`. Use `long_input=True` or `--long-input` to analyze the full text. `long_input_used` records an attempt above the short-input limit. No truncation occurs.

In a combined verdict request, `analysis_failures` identifies any query or opinion task that could not run. A question within the limit can still be scored when the answer exceeds it. The two-field API raises an exception when processing fails. Use the combined result for per-task diagnostics.

## Annotate your own data

The evaluation command accepts reviewed UTF-8 JSONL. Each line is one observation with `query`, `group_id`, and `query_language`. Include `answer_language` for a nonblank answer. Supported tags are `en`, `ko`, `ar`, `th`, and `mixed`. Preserve original text for offsets.

```jsonl
{"group_id":"filter-care","query_language":"en","answer_language":"en","query":"How do I replace the filter?","answer":"Turn off the fan.","answer_verdict":{"status":"classified","label":"neutral","evidence_spans":[{"source":"answer","start":0,"end":17}]}}
{"group_id":"availability","query_language":"en","query":"Is it in stock?","query_sentiment":"neutral","answer_verdict":{"status":"unavailable","label":null}}
```

- Submit `answer_verdict` with `status`, `label`, and optional `evidence_spans`. A reviewed but unresolved answer uses `needs_review` and `null`. Omit unreviewed verdicts or use `null`.
- Annotate query sentiment and individual opinions only if you want to score those tasks. For a reviewed query tie, use `"query_review":"tie"` and omit the sentiment. For a reviewed answer with no opinions, use `"answer_evaluations":[]`. Omit that field on a present but unreviewed answer.
- An annotated opinion has four keys. `target` and `aspect` accept a query or answer span, or `null`. `evidence` requires an answer span. `sentiment` takes one of the three labels. Each span uses only `source`, `start`, and `end`.
- Group repeated answers, translations, and variants of the same question under one `group_id`. Assign independent repeated runs different `observation_id` values within the group, even for identical text. The loader merges complementary reviews of the same observation and flags duplicate or conflicting records. `query_holder`, `answer_kind`, and `query_only_target` supply optional evaluation subsets.

## Read an evaluation report

Run from the repository root. The evaluator predicts from the original inputs and then compares those predictions with the annotations. Each observation contributes at most one verdict.

```bash
senti-lens evaluate examples/verdict-test.jsonl --long-input
senti-lens evaluate examples/test.jsonl --long-input
```

```python
from senti_lens import Analyzer, evaluate, load_jsonl

report = evaluate(Analyzer(), load_jsonl("examples/verdict-test.jsonl"), long_input=True)
scores = report["answer_verdict"]
print(scores["total_answers"], scores["classified"], scores["gold_classified"])
print(scores["labels"], scores["macro_f1"], scores["group_mae_pp"])
```

| Field under `answer_verdict` | Meaning |
| --- | --- |
| `total_observations`, `total_answers` | Count all observations and nonblank answers, respectively. `reviewed_answers` counts nonblank answers with a verdict annotation. |
| `classified`, `gold_classified` | Model and reviewer counts for which a sentiment label was assigned, each on the verdict-reviewed subset. |
| `labels`, `macro_f1` | Precision, recall, F1, and counts for each label. Macro F1 requires all three reference sentiments. |
| `polarity_reversals`, `abstention_rate` | Positive-to-negative and negative-to-positive errors. Abstention rate divides predicted `needs_review` by reviewed nonblank answers. Inspect `status_counts` for failures and unavailable answers. |
| `label_proportions` | Each side divides its label counts by its own classified count. `difference_pp` is the predicted share minus the reviewed share, in percentage points. |
| `group_mae_pp`, `groups_with_ratios` | Mean absolute label-share difference across the three labels and equally weighted eligible query groups. A group needs a nonzero denominator on both sides. An empty eligible set yields `null`. |
| `groups`, `languages`, `evidence` | Per-group and per-language breakdowns. Evidence scoring counts exact span sets and measures character overlap on replies with reference evidence. |

Top-level `languages` reports query-label accuracy by class and exact opinion-record precision, recall, and F1 under `answer.inference`. Each opinion match requires the same source offsets, target, aspect, and sentiment. The report includes error counts when reviewed tasks exceed a limit.

## Evaluation data

The repository includes authored examples and tools to restore pinned public data. Some historical filenames contain `train` or `dev`. They are reviewed inputs for offline comparison. Inference does not open them.

| Dataset | What it can measure |
| --- | --- |
| [HelpSteer3 pairs](data/helpsteer3-verdict/README.md) | Different model replies to the same Korean questions, with added whole-answer annotations |
| [WildChat pilot](data/wildchat-pilot/README.md) and [reserve](data/wildchat-reserve/README.md) | Recorded conversations and a Korean verdict-reviewed subset |
| [WildChat development sample](data/wildchat-expansion/README.md) | Complete long replies across four languages |
| [EmoWOZ DialMAGE](data/emowoz-query/README.md) | Human-annotated English query sentiment |
| [TyDi QA](data/tydi-query-only/README.md) | Question-only inputs in four languages |

### Measured Korean verdict results

These results use `sentilens-rules-v2` with full inputs. *Matches* counts exact labels out of all reference-classified answers, including any the algorithm deferred. *Classified* counts predictions among all nonblank reviewed answers. The authored file also has one missing-answer observation.

| Evaluation set | Matches | Classified / nonblank | Macro F1 | Positive ↔ negative reversals |
| --- | ---: | ---: | ---: | ---: |
| Authored regression examples | 19/21 | 19/22 | 0.958 | 0 |
| Recorded WildChat replies | 9/23 | 17/25 | 0.376 | 0 |
| Paired HelpSteer3 replies | 4/14 | 12/16 | — | 0 |

The authored cases exercise the rule design. On WildChat, the rules recognized all three reference positives and missed all three negatives. Each question has a single recorded reply. HelpSteer3 has two answers per question and no reference negatives. The algorithm missed all three reference positives there. The mean absolute label-share difference was 42.9 percentage points over seven of its eight groups with defined ratios. Both public datasets use a single Codex annotation pass for these verdicts. They provide limited evidence for accuracy on other questions or platforms. Use the restoration and scoring commands in each dataset guide to reproduce the results. [WildChat](data/wildchat-pilot/README.md#korean-whole-answer-verdicts) · [HelpSteer3](data/helpsteer3-verdict/README.md#evaluate-the-rules)

One regression example describes poor suitability for rough trails and recommends the bicycle for a flat commute. The rules defer on the rough-trail question. Other recurring difficulties include recommendations expressed through a purchase or return decision, competing use cases, and opinions inside text the question asks the writer to generate.

## Migration from 0.1

Version 0.2 replaces the checkpoint-based implementation. Construct `Analyzer()` directly. Drop the checkpoint positional argument from `senti-lens analyze` and `senti-lens evaluate`. The JSONL annotation format and original-text span convention carry over. Expect prediction values, evidence, reason codes, and evaluation results to change. Start a new series when comparing algorithm versions.

The `train` API and command, checkpoint saving, learned confidence thresholds, and neural proposal diagnostics belong to 0.1. Calling `Analyzer.load(path)` raises a migration error before reading the path. To reproduce a previous run, use its original checkpoint in a separate environment with the pinned implementation. [Checkpoint-based release source](https://github.com/sunlee334/senti-lens/tree/47e7d5e2021e0c35a8772c7c18d42b962adab4c1)

## Contributing

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Lexical expressions and purpose aliases live in `src/senti_lens/rules_lexicon.py`. Subject binding, negation, attribution, ranking, and evidence mapping live in `src/senti_lens/rules.py`. Bump the algorithm identifier when shipping a change that affects predictions.

Add a minimal pair when changing a rule. Useful pairs change only the target, purpose, author, negation, or position of the conclusion. Verify the label and slice the returned evidence from the original text. For evaluation changes, check the denominators when some observations are missing, unreviewed, or unresolved. [Behavior specification](openspec/specs/sentiment-analysis/spec.md) · [Report an issue](https://github.com/sunlee334/senti-lens/issues)

## License

The code and examples authored for this project use the MIT License. Each upstream dataset has separate terms in its linked guide. [MIT License](LICENSE)
