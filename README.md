# SentiLens

SentiLens is a Python library and CLI for classifying an LLM reply as positive, neutral, or negative toward the subject of the user's question. Pass the original question and the reply your application received. SentiLens runs offline using fixed linguistic rules and returns the passage supporting its verdict. If the reply gives too little evidence, it returns `needs_review`.

The question supplies the subject and intended use. The default output contains one `answer_verdict` for the reply. A missing or blank reply returns `unavailable`.

The verdict rules focus on Korean. The library also recognizes a limited set of English, Arabic, and Thai expressions. The rules are part of the source distribution. Adding reviewed JSONL changes the material you can evaluate. Changing predictions requires changing the algorithm.

[Quickstart](#quickstart) · [How decisions work](#how-decisions-work) · [Output reference](#output-reference) · [Evaluation](#read-an-evaluation-report)

## Installation

Use Python 3.10 or later. Run the following from your checkout. A virtual environment is optional.

```bash
python -m pip install .
senti-lens --help
```

## Quickstart

The user asks about a film. The LLM describes a sad viewing experience and recommends the film. The recommendation determines the verdict.

```python
from senti_lens import Analyzer

query = "이 영화는 어때?"
reply = "보는 내내 슬프고 마음이 무거웠어요. 꼭 추천합니다."
verdict = Analyzer().analyze(query, reply, long_input=True)["answer_verdict"]
print(verdict["label"])  # positive
for span in verdict["evidence_spans"]:
    print(reply[span["start"]:span["end"]])  # 꼭 추천합니다
```

For several LLM replies to the same question, classify each reply independently. The labels below are `positive`, `neutral`, and `negative`, in that order.

```python
analyzer = Analyzer()
replies = ["꼭 추천합니다.", "상영 시간은 100분입니다.", "추천하지 않습니다."]
labels = [analyzer.predict_answer_verdict(query, reply, long_input=True)["label"] for reply in replies]
```

```bash
senti-lens analyze '이 영화는 어때?' \
  --answer '보는 내내 슬프고 마음이 무거웠어요. 꼭 추천합니다.' --long-input
senti-lens analyze 'B는 넓은 거실에 적합한가요?' \
  --answer 'A는 풍량이 부족해 거실에는 권하지 않습니다. 대신 B를 추천합니다.'
senti-lens analyze 'How much does the lamp weigh?' --answer 'It weighs 200 g.'
```

`senti-lens analyze` prints `{"answer_verdict": ...}`. The Python method `predict_answer_verdict` returns the inner dictionary directly. All CLI results use JSON on standard output.

## How decisions work

In v4, the requested task helps identify whose judgment an answer expresses. A recommendation in requested advertising copy can be neutral as an answer to the writing task. A separate personal assessment can provide an authored verdict. The rules also look for decisions expressed as actions. For example, `두 번 다시 제 돈 주고 보지 않겠습니다` conveys a negative verdict about a film. A correction or withdrawal changes the earlier assessment within its subject and use.

SentiLens looks for authored opinions in source-local clauses. Its rules associate evaluative expressions with nearby target mentions, use contexts, and attribution cues. A statement that quotes a reviewer can carry a different sentiment from the writer's own conclusion. The decision uses the direction of the writer's recommendation and its applicability to the question. In a Korean comparison such as `A는 B보다 나은가요?`, the topic is A and B is the comparison reference. A direct conclusion can outweigh praise for an individual property, even when the writer omits the use in the conclusion. An explicit recommendation for the requested use takes precedence over a general recommendation. Equally ranked opposing judgments support a balanced verdict. In the absence of an applicable opinion, a separate rule looks for a factual statement, procedure, or balanced explanation. A quoted opinion alone leaves the writer’s judgment unresolved. A writer who declines to endorse someone else’s recommendation may still have no settled position. SentiLens returns `needs_review` in that case. A separate first-person judgment can settle the verdict.

A qualification can follow a recommendation. For example, `추천합니다. 단, 실내에서만 쓰는 경우에 한합니다.` recommends indoor use. A living room qualifies, outdoor use conflicts, and a reading question alone leaves the location open. The verdict citation includes the restriction. The rules use explicit relationships for known uses. Embedded uncertainty such as `좋은지는 모르겠습니다` and a courtesy closing such as `감사합니다` contribute no product opinion.

For example, a writer can report a complaint about the microphone, then recommend the headset for meetings. A factual description of how to replace the filter can instead support a neutral verdict. A request to identify the missing model calls for review. The rules can miss paraphrases, unfamiliar names, discourse across sentences, and unstated preferences. Returned evidence identifies the text used by the algorithm so a caller can inspect such decisions.

## Output reference

Read `answer_verdict.label` for the reply's polarity and `answer_verdict.evidence_spans` for the passages that support it.

| Verdict status | Label | Interpretation |
| --- | --- | --- |
| `classified` | `positive` | The writer favors or recommends the target for the requested use. |
| `classified` | `negative` | The writer criticizes, rejects, or advises against the target for that use. |
| `classified` | `neutral` | The algorithm recognizes factual or procedural content, or a judgment with no overall preference. |
| `needs_review` | `null` | The rules cannot establish a sufficiently clear judgment for the question. |
| `unavailable` | `null` | The answer is absent, empty, or blank. |
| `failed` | `null` | The configured size limit or an allocation failure prevented processing. |

`reason` identifies the decision rule or failure. `model_version` carries the algorithm identifier, also exported as `senti_lens.ALGORITHM_VERSION`. Verdict evidence always refers to the original answer. Offsets are zero-based Unicode code points with an exclusive end. Use the original Python string for slicing. Normalizing whitespace or Unicode before slicing can change the positions.

Common decision reasons include `behavioral_intent`, `generated_content`, `suggested_options`, `declined_request`, `direct_recommendation`, `direct_rejection`, `direct_support`, `direct_opposition`, `author_assessment`, `balanced_assessment`, `factual_response`, and `procedural_response`. An unresolved decision returns `insufficient_context`. A missing answer returns `missing_answer`.

### Long inputs

`Analyzer(max_chars=384)` sets the default short-input limit. The CLI equivalent is `--max-chars 384`. `input_chars` counts the question and nonblank answer together. A verdict beyond the limit returns `failed` with `reason="input_too_long"`. Use `long_input=True` or `--long-input` to analyze the full text. `long_input_used` records an attempt above the short-input limit. No truncation occurs.

## Annotate your own data

The evaluation command accepts reviewed UTF-8 JSONL. Each line is one observation with `query`, `group_id`, and `query_language`. Include `answer_language` for a nonblank answer. Supported tags are `en`, `ko`, `ar`, `th`, and `mixed`. Preserve original text for offsets.

```jsonl
{"group_id":"filter-care","query_language":"en","answer_language":"en","query":"How do I replace the filter?","answer":"Turn off the fan.","answer_verdict":{"status":"classified","label":"neutral","evidence_spans":[{"source":"answer","start":0,"end":17}]}}
{"group_id":"availability","query_language":"en","query":"Is it in stock?","answer_verdict":{"status":"unavailable","label":null}}
```

- Submit `answer_verdict` with `status`, `label`, and optional `evidence_spans`. A reviewed but unresolved answer uses `needs_review` and `null`. Omit unreviewed verdicts or use `null`.
- Group repeated answers, translations, and variants of the same question under one `group_id`. Assign independent repeated runs different `observation_id` values within the group, even for identical text. The loader merges complementary reviews of the same observation and flags duplicate or conflicting records.

## Read an evaluation report

Run from the repository root. The evaluator predicts from the original inputs and then compares those predictions with the annotations. Each observation contributes at most one verdict.

```bash
senti-lens evaluate examples/verdict-test.jsonl --long-input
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
| `decision_quality` | For reference-labelled replies, `coverage` is the fraction assigned a label, `accuracy` counts deferrals and failures as misses, and `accuracy_when_decided` scores only predictions with a label. `classified_on_review` counts labels assigned to replies the reference marked unresolved. Ratios with a zero denominator are `null`. |

## Evaluation data

The repository includes authored examples and tools to restore pinned public data. Some historical filenames contain `train` or `dev`. They are reviewed inputs for offline comparison. Inference does not open them.

| Dataset | What it can measure |
| --- | --- |
| [HelpSteer3 pairs](data/helpsteer3-verdict/README.md) | Different model replies to the same Korean questions, with added whole-answer annotations |
| [WildChat pilot](data/wildchat-pilot/README.md) and [reserve](data/wildchat-reserve/README.md) | Recorded conversations and a Korean verdict-reviewed subset |
| [WildChat development sample](data/wildchat-expansion/README.md) | Complete long replies across four languages and a blind Korean verdict sample |

### Measured Korean verdict results

Both rule versions processed the complete original replies with `--long-input`. Matches count all reference-labelled answers, including any the algorithm deferred. Decided accuracy counts only reference-labelled answers to which v4 assigned a label.

| Korean evaluation set | v3 matches | v4 matches | v4 decided accuracy | v4 Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Authored regression test | 19/21 | 19/21 | 19/19 | 0.914 |
| WildChat pilot + reserve | 9/23 | 15/23 | 15/19 | 0.606 |
| HelpSteer3 test | 4/14 | 10/14 | 10/12 | — |
| WildChat expansion | 2/9 | 4/9 | 4/9 | — |
| Disclosed authored challenge | 1/20 | 18/20 | 18/18 | 0.909 |
| HelpSteer3 blind | 5/17 | 8/17 | 8/13 | — |
| HelpSteer3 confirmation | 8/18 | 9/18 | 9/14 | — |
| Final blind polarity challenge | 6/25 | 11/25 | 11/12 | 0.56 |

Across the five recorded evaluation sets, v4 matched 46 of 81 reference-labelled replies, up from 28 for v3. Always predicting neutral matched 60. On the final authored challenge, v4 correctly identified 5 of 10 positives, 5 of 7 neutrals, and 1 of 8 negatives. It deferred on six negatives and reversed one. Reproduce this set with `senti-lens evaluate examples/verdict-polarity-holdout-ko.jsonl --long-input`.

Both authored challenges were labelled separately from implementation. After two rounds, the first challenge was disclosed to diagnose action and scope errors. Only the final polarity challenge was sealed through the last revision. The model annotators for the additional real replies had no access to either classifier’s predictions. The confirmation groups were sealed through the second revision. No individual real evaluation example was used in the final revision. The three new recorded samples contain no reference negatives. The single-pass reference labels and small sample sizes limit generalization. [Research, class-specific results and limitations](docs/answer-verdict-reliability.md) · [WildChat restoration](data/wildchat-expansion/README.md#blind-korean-verdicts) · [HelpSteer3 restoration](data/helpsteer3-verdict/README.md)

## Contributing

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Lexical expressions and use aliases live in `src/senti_lens/rules_lexicon.py`. The communicative purpose of a reply is handled in `src/senti_lens/reply_purpose.py`. Korean advice about taking or ruling out an option is handled in `src/senti_lens/choice.py`. Subject binding, negation, attribution, ranking, and evidence mapping live in `src/senti_lens/rules.py`. Bump the algorithm identifier when shipping a change that affects predictions.

Add a minimal pair when changing a rule. Useful pairs change only the target, purpose, author, negation, or position of the conclusion. Verify the label and slice the returned evidence from the original text. For evaluation changes, check the denominators when some observations are missing, unreviewed, or unresolved. [Behavior specification](openspec/specs/sentiment-analysis/spec.md) · [Report an issue](https://github.com/sunlee334/senti-lens/issues)

## License

The code and examples authored for this project use the MIT License. Each upstream dataset has separate terms in its linked guide. [MIT License](LICENSE)
