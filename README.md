# SentiLens

SentiLens uses fixed linguistic rules to classify the LLM writer’s final judgment as positive, neutral, or negative. The question identifies the subject, intended use, and task. Each reply supplies its own evidence and is judged independently. The analyzer recognizes expressions in Korean, English, Thai, Arabic, Japanese, Chinese (Simplified and Traditional), and German. It runs locally without translation, model weights or a network service.

## How to use SentiLens

From the repository root, install the package with `python -m pip install .` using Python 3.10 or later. Pass the question and the reply your application already received. Classification runs offline.

```python
from senti_lens import Analyzer

analyzer = Analyzer()
query = "What do you think of this film?"
reply = "The story made me sad. I recommend it."
verdict = analyzer.predict_answer_verdict(query, reply, long_input=True)
print(verdict["label"])                        # positive
print(verdict["evidence_spans"][0]["text"])    # I recommend it
```

The CLI returns the same verdict under `answer_verdict`.

```bash
senti-lens analyze 'What do you think of this film?' \
  --answer 'The story made me sad. I recommend it.' --long-input
```

Pass the original text in its own language. For example, `analyzer.predict_answer_verdict("Wie findest du diesen Film?", "Ich kann ihn nicht empfehlen.")` returns `negative`. Evidence offsets always refer to the original reply, including when it contains Arabic vowel marks or decomposed Korean text.

The default limit is 4,096 Unicode code points for the question and reply combined. Set a different limit with `Analyzer(max_chars=...)` or `--max-chars`. Use `long_input=True` or `--long-input` to process a complete reply beyond that limit. Read `status` when `label` is null. An unclear judgment returns `needs_review`, a missing reply returns `unavailable`, and a processing failure returns `failed`.

## How decisions work

1. **Identify the target.** In “Is A better than B?”, A is the subject and B is the comparison. If the question asks about a particular use, the rules check whether the writer’s assessment applies to it.
2. **Identify the speaker and the task.** The rules look for the writer’s own assessment. If the user asks for advertising copy, a recommendation inside that copy can count as neutral fulfillment of the writing task. A separate personal endorsement can support a positive verdict. A quotation from a reviewer alone leaves the writer’s position unresolved.
3. **Resolve the conclusion.** The rules consider the action the writer recommends or personally chooses. A decision to pass on a purchase can outweigh praise for one feature. When the question proposes a change, a decision to keep using the original item can reject that change. Advising the reader to skip a film is negative. Simply declining to advise avoidance leaves the writer's position unresolved.
4. **Check the scope.** “If you need GPS, don't buy it” applies when the question states that GPS is required. Without that information, the condition remains unresolved. An author who says “If it were my money, I'd leave it on the shelf” expresses a personal decision to pass. A stated change of mind can replace an earlier view of the same option.
5. **Choose a verdict.** Support or endorsement yields `positive`. Rejection or advice against the target yields `negative`. A relevant fact, procedure, or equally ranked opposing assessments can yield `neutral`. If the rules cannot establish the target or find enough applicable evidence, they return `needs_review` with a null label.

## Evidence for a verdict

For the question “What do you think of this film?”, each row shows the rule that fired and the exact passage it selected from the reply.

| LLM reply | Verdict | Reason | Selected passage |
| --- | --- | --- | --- |
| The story made me sad. I recommend it. | `positive` | `direct_recommendation` | I recommend it |
| I would not recommend it. | `negative` | `direct_rejection` | I would not recommend it |
| I recommend avoiding it. | `negative` | `direct_rejection` | I recommend avoiding it |
| According to reviews, it is excellent. | `needs_review` | `insufficient_context` | — |
| The digital copy is 4 GB. | `neutral` | `factual_response` | The digital copy is 4 GB |
| Which film do you mean? | `needs_review` | `insufficient_context` | — |

In the first reply, the writer describes sadness during the film and then recommends it. The recommendation determines the verdict. Its entry in `evidence_spans` starts at Unicode code point 23 and ends just before 37. Slicing the original reply as `reply[23:37]` returns `I recommend it`. The `reason` field identifies the rule behind that selection. The rules do not estimate the probability that a verdict is correct.

## Why the rules track the writer and target

The same words can express a reviewer's opinion, a line of advertising copy, or the writer's own recommendation. Structured sentiment analysis connects an opinion to its speaker, target, and supporting expression. Research on implicit sentiment also examines what an actor chooses to do. SentiLens applies those ideas when it selects a passage from the reply. [Structured sentiment analysis](https://aclanthology.org/2022.semeval-1.180/) · [Event-centered implicit sentiment](https://aclanthology.org/2021.emnlp-main.551/)

The reader also compares the scope of an instruction with the action proposed in the question. The same reply, “Reprint only the badges with changed names,” can support three different verdicts.

| Question | Verdict | Basis |
| --- | --- | --- |
| Should I reprint every badge? | `negative` | The writer limits the proposed work to a subset. |
| Should I reprint only the badges with changed names? | `positive` | The writer endorses the proposed restriction. |
| Which badges should I reprint? | `neutral` | The writer explains the procedure. |

### Short replies and indirect choices

Version 8 compares the outcome the writer chooses with the action under consideration. Keeping an existing item can rule out replacing it. Letting a subscription lapse can rule out renewal. Staying on a free plan can rule out upgrading. These inferences require a shared subject and mutually exclusive choices. Keeping a device as a spare leaves room for a replacement.

| Question | LLM reply | Verdict | Basis |
| --- | --- | --- | --- |
| Should I replace my laptop? | I’d keep my current laptop. | `negative` | The writer rejects the change. |
| Should I keep using my laptop? | I’d keep my current laptop. | `positive` | The writer endorses continued use. |
| ควรซื้อรุ่นนี้ตอนนี้ไหม | ซื้อค่ะ | `positive` | The writer says to buy the item now. |
| เมื่อวานซื้อรุ่นนี้ไหม | ซื้อค่ะ | `neutral` | The writer confirms a past purchase. |
| ควรซื้อรุ่นนี้ตอนนี้ไหม | อย่าเพิ่งซื้อครับ | `negative` | The writer rejects buying now. |
| ควรซื้อรุ่นนี้ไหม | อย่าเพิ่งซื้อครับ | `needs_review` | Postponement alone leaves the eventual purchase open. |

In Thai, a polite ending can mark the end of a decision before the next fact or explanation. It carries no direction by itself. The reader checks the verb against the proposed action and keeps a governing prohibition or delay in the cited passage. A reminder to buy and an instruction to wait can both contain the word for “buy.” [Thai advice strategies](https://digital.car.chula.ac.th/chulaetd/24110/) · [Focus of negation](https://aclanthology.org/2020.acl-main.743/)

### Reliability limits

Rules cover selected constructions in each language. Unfamiliar verbs, implied conditions, shifts in speaker and several competing choices can produce missed or incorrect decisions. A verdict applies only to the requested action, use and time. Review the evidence before relying on an automatic decision.

## Evaluate your own replies

To compare predictions with your own labels, save one JSON object per line in a UTF-8 file such as `reviews.jsonl`. Give replies to the same question the same `group_id`. Use `ko`, `en`, `th`, `ar`, `ja`, `zh`, `de`, or `mixed` for language metadata. Evaluation groups the results by answer language. Inference reads the text itself.

```jsonl
{"group_id":"film-1","query_language":"en","answer_language":"en","query":"What do you think of this film?","answer":"I recommend it.","answer_verdict":{"status":"classified","label":"positive"}}
```

```bash
senti-lens evaluate reviews.jsonl --long-input
```

Read `answer_verdict.decision_quality` for coverage, accuracy across all reference-labelled replies, and accuracy among automatic decisions. Class precision, recall and macro-F1 use replies with a reference label. When a reviewer leaves a reply unresolved and the analyzer assigns a label, `classified_on_review` counts it separately.
