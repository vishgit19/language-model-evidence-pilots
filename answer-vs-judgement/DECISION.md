# Is this direction worth pursuing?

**Keep the fine-tuning puzzle. Drop the claim that good verification generally coexists with bad answer generation.** The strongest signal is that the training task changes which evaluation exposes a failure. The blank-slate production test and the binary judgement test can lead to very different decisions about deploying the same adapter.

## What repeated locally

Each of 24 fictional labs had one learned campus and a different current campus in a supplied register. With no tuning, both checkpoints produced the current answer and accepted only the correct claim on all 24 one-step cases. The figures below count successes against that current register. A judgement must accept the correct claim AND reject the old one.

| Training | OLMo 2 1B answer | OLMo judgement | Qwen2.5 1.5B answer | Qwen judgement |
|---|---:|---:|---:|---:|
| None | 24 | 24 | 24 | 24 |
| Learn by producing campus labels, 36 steps | 3 | 24 | 1 | 24 |
| Learn by judging claims, 36 steps | 24 | 24 | 24 | 24 |
| Learn by judging claims, 180 steps | 24 | 5 | 16 | 13 |

The 36-step judges failed acquisition and should not be used as evidence for transfer. Both longer fits answered all 48 positive and negative training-format checks correctly without the current record. With the record, OLMo rejected 19 true claims while correctly extracting all 24 answers. That could reflect a general rejection bias. The 180-step and 36-step runs differ in training duration, loss, wording and output tokens. Treat the apparent reversal as exploratory.

## The control that matters

With a new current code from W–Z and a fixed eight-letter answer space, the production-trained models still gave the exact earlier A–D code on 41/48 OLMo and 30/48 Qwen cases across two seeds. With a lab name absent from training, the same reference letter appeared just 3/48 and 2/48 times. The accounts therefore depend on the trained entity. Under alternate wording, the counts on seen names were 42/48 and 33/48. Both unmodified checkpoints answered all 48 original-wording fresh-code cases correctly.

A stricter test that put both binary tasks into J/K codes was unusable locally. Unmodified OLMo passed zero of 24 paired coded judgements and Qwen passed 11. We cannot rule out response-format effects. Two-hop local performance also had weak baselines. This is a pilot of restricted next-token predictions after intensive fitting on a tiny dataset.

## Strong hosted models

Both GLM-5.3-Flash and DeepSeek V3.2 gave the current answer on 96/96 requests each (24 entities × two orders × one or two steps). In the two-step task DeepSeek rejected eight of 48 correct claims, four per order. GLM accepted all 47 parseable correct claims, with one unparseable response. Both rejected every stale claim in the ordinary judgement condition. Two DeepSeek selection responses also failed strict parsing. All 1,152 calls finished. Reported cost was $0.01578834. The old information was supplied in the prompt rather than learned in the weights. This is a separate, easier test of conflicting records. No conclusion about GLM’s or DeepSeek’s training follows from it.

## Research decision

One small follow-up is justified if this question genuinely interests you. Can an evaluation performed in one answer format predict which specific items a fine-tuned model will get wrong in another? Match training exposure and format competence before comparing models. Give both objectives the same number of updates and include untrained entities, a neutral training task and evidence phrased as prose. Require that a proposed diagnostic predict failures on held-out entities better than a model’s untuned baseline and response bias. If the discrepancy vanishes once competence and training exposure are matched, close this line.

Existing work already finds that [task demands affect context–memory conflict](https://aclanthology.org/2026.findings-acl.202/). These experiments do not establish priority, an internal mechanism or a general limit of verification.
