# SentiLens

SentiLens uses fixed linguistic rules to classify the LLM writer’s final judgment as positive, neutral, or negative. The question identifies the subject, the intended use, and the task. Each reply supplies its own evidence and is judged independently.

## How decisions work

1. **Identify the target.** In `A는 B보다 나은가요?` (“Is A better than B?”), A is the subject and B is the comparison. If the question asks about a particular use, the rules check whether the writer’s assessment applies to it.
2. **Identify the speaker and the task.** The rules look for the writer’s own assessment. If the user asks for advertising copy, a recommendation inside that copy can count as neutral fulfillment of the writing task. A separate personal endorsement can support a positive verdict. A quotation from a reviewer alone leaves the writer’s position unresolved.
3. **Resolve the conclusion.** The rules consider negation, conditions, and decisions expressed through actions such as choosing an option or refusing to buy it again. An explicit correction can replace an earlier judgment about the same subject and use. A direct recommendation can outweigh a remark about one feature.
4. **Choose a verdict.** Support or endorsement yields `positive`. Rejection or advice against the target yields `negative`. A relevant fact, procedure, or equally ranked opposing assessments can yield `neutral`. If the rules cannot establish the target or find enough applicable evidence, they return `needs_review` with a null label.

## Evidence for a verdict

For the question `이 영화는 어때?` (“What do you think of this film?”), each row shows the rule that fired and the exact passage it selected from the reply.

| LLM reply | Verdict | Reason | Selected passage |
| --- | --- | --- | --- |
| 보는 내내 슬프고 마음이 무거웠어요. 꼭 추천합니다. | `positive` | `direct_recommendation` | 꼭 추천합니다 |
| 두 번 다시 제 돈 주고 보지 않겠습니다. | `negative` | `behavioral_intent` | 두 번 다시 제 돈 주고 보지 않겠습니다 |
| 상영 시간은 100분입니다. | `neutral` | `factual_response` | 상영 시간은 100분입니다 |
| 어느 영화를 말씀하시는 건가요? | `needs_review` | `insufficient_context` | — |

In the first reply, the writer describes sadness during the film and then recommends it. The recommendation determines the verdict. Its entry in `evidence_spans` starts at Unicode code point 21 and ends just before 28. Slicing the original reply as `reply[21:28]` returns `꼭 추천합니다`. The `reason` field identifies the rule behind that selection. The rules do not estimate the probability that a verdict is correct.
