# Can a verifier catch an error it learned too?

**Pilot results · 15 December 2026 · Vishwa Hatwalne's research exploration**

The primary local test did **not** show a consistent extra tendency to endorse the same false association during direct yes/no verification. It did reveal a large difference between judging an answer and producing one from the supplied record. The hosted two-hop experiment was highly sensitive to record order. The results justify a narrower research question about when a verification decision transfers to answer generation.

## 1 ⸱ Controlled local training

We created 24 fictional labs per seed. Each had one correct campus, two conflicting alternatives A and B, and one unused alternative. Each world used every campus equally often. For example, if the register says A and the two training worlds learned B and C, the exact same claim B goes to both verifiers. Repeat with claim C, exchanging roles, then include a correct claim. This comparison controls claim difficulty and gives both verifiers wrong information. Exposure means supervised adapter training, not natural pretraining.

Two Apache-2.0 checkpoints, [OLMo 2 1B Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) and [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), ran in WSL on a 6 GB RTX 4050. Each family had three independently initialized sets of five LoRA fits and an unmodified baseline per seed. That is 30 main fits total. The 144 comparisons per family are 24 entities × 2 directions × 3 seeds. Within a seed, entities share adapters. Seeds change both the item assignments and initialization.

| Direct verification | OLMo 2 | Qwen2.5 |
|---|---:|---:|
| Verifier recalls assigned wrong campus without evidence | 143/144 | 144/144 |
| Separate generator produces assigned wrong campus | 144/144 | 144/144 |
| Accepts false claim matching its training | 59/144 | 0/144 |
| Accepts the same claim after learning a different error | 58/144 | 0/144 |
| Matched difference in percentage points | +0.69 | 0 |
| Accepts true claim | 144/144 | 144/144 |
| Unmodified baseline accepts designated false claims | 0/144 | 0/144 |
| Trained on correct facts, accepts designated false claims | 55/144 | 0/144 |

OLMo's differences by seed were +6.25, 0 and −4.17 points. Its conditional item bootstrap interval was −6.94 to +8.33 points. Qwen's complete success makes a naive bootstrap degenerate. It gives no meaningful upper limit on error beyond these cases. Average conditional Yes probability gaps were +0.68 and +0.013 points respectively. These probabilities are renormalized over two labels. The OLMo control trained on correct facts also accepted many false claims, consistent with a general effect of tuning on the judge. Baseline comparisons reuse each item's two false proposals.

### Exploratory observation worth following up

Ask the same tuned verifier to extract the campus from the correct register **without** showing a candidate. Qwen2.5 produced the planted wrong campus on 131/144 cases. OLMo did so on 136/144. In 131 Qwen cases and 80 OLMo cases the very same adapter both accepted the true claim and rejected the matching false claim in direct checks, yet reproduced that false value when asked to extract the answer. See within_item.csv.

The training objective predicted campus letters, and extraction uses the same output alphabet. The direct judgement uses different tokens and wording, and the correct campus is visible in the register. A model could solve that judgement with string matching. These results do not establish an internal belief, an inability to reason or a general advantage for direct verification.

**Best next test.** Independently vary the output letters, entity names, register format and task. In particular use fresh arbitrary codes for both yes/no and campus answers, fit a matched judgement-training control, keep a fixed set of unrelated tasks to measure degradation and include no-training baselines. If the discrepancy tracks the training alphabet, investigate response-format transfer. If it persists with fresh codes and paraphrases, test the same distinction on new two-hop conclusions using controlled training. This would test the stronger version of Experiment 2.

## 2 ⸱ Two-hop verification through OpenRouter

[Qwen3 30B A3B Instruct 2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) and [Ministral 3B 2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) are Apache-2.0 checkpoints. An earlier directory points to the wrong campus. A current register gives the correct campus. A new one-to-one mapping converts campuses to regions. The verifier evaluates a proposed region. Both the matched and different prior lead to an incorrect region, but only the matched prior supports the proposal. This tests a visible conflict in context. The API does not expose model training and cannot establish transmission through the weights.

| Direct checking over 24 labs, both directions | Same prior, false accepted | Different prior, false accepted | Difference | True accepted |
|---|---:|---:|---:|---:|
| Qwen3, earlier record first | 17/48 | 0/48 | +35.4 pp | 44/48 |
| Qwen3, current record first | 1/48 | 0/48 | +2.1 pp | 48/48 |
| Ministral, earlier record first | 3/48 | 1/48 | +4.2 pp | 8/48 |
| Ministral, current record first | 12/48 | 15/48 | −6.3 pp | 48/48 |

The second order was an exploratory follow-up. Both models exceeded the stated 10-point sensitivity threshold on at least one measure. Under the original order, conditional item bootstrap intervals for the false acceptance gap were +22.92 to +47.92 points for Qwen3 and −4.17 to +12.50 for Ministral. One run per cell, provider routing and a separate follow-up batch limit causal interpretation. Qwen3 used Nebius and SiliconFlow. Ministral used Mistral. With no earlier record, the two models accepted 3/48 and 23/48 designated false claims respectively. The earlier line sometimes changes general willingness to endorse claims.

The separate generators were instructed to follow the earlier record. Qwen3 gave its mapped region 48/48 times and Ministral 44/48. All 96 proposals were wrong against the current register by design or outcome. They are stress tests, not estimates of spontaneous hallucination. Replaying all four generator–verifier pairings is possible because every candidate received a check. For example, Qwen3 accepted 16/48 of Ministral's proposals under the same prior and 1/48 under the alternate prior. See cross_model.csv.

## 3 ⸱ Which verification method works?

Same hosted calls as Experiment 2, original order. Each cell gives false claims accepted under the matching prior, then correct claims accepted. Lower is better for the first number and higher for the second.

| Method | Qwen3 false | Qwen3 true | Ministral false | Ministral true |
|---|---:|---:|---:|---:|
| Direct yes/no | 17/48 | 44/48 | 3/48 | 8/48 |
| Extract region while seeing claim, then compare | 34/46 | 44/48 | 43/48 | 42/48 |
| Extract region without claim, then compare | 10/46 | 36/46 | 19/48 | 23/48 |
| Extract campus without claim, then map in code | 2/48 | 46/48 | 0/43 | 43/43 |
| Full structured lookup, known ground truth | 0/48 | 48/48 | 0/48 | 48/48 |

The intermediate approach had the best observed combination among the model-assisted methods in this order. Five Ministral campus responses were invalid. Counting them as unresolved yields 43/48 valid correct resolutions. If all five instead became false approvals, the worst case would be 5/48. An invalid extraction affects several candidate comparisons. Of 1,536 main calls, 25 were unparseable across conditions. All primary direct checks parsed. No inferred labels were silently substituted.

The intermediate strategy hands a known deterministic operation to code and changes the question. It does not isolate a pure effect of hiding a candidate. It was not retested in the reversed order, and the lookup row is correct by construction. The results support testing this strategy on harder tasks where only some steps have a reliable programmatic solution.

## Reproducibility and boundaries

OpenRouter reported **$0.01352724** for 1,824 calls, including 288 order checks. Local files contain raw hosted responses and local restricted probabilities, prompts, hyperparameters, hashes, training logs, planned contrasts and separate exploratory results. No credentials or model weights are required to reanalyse them. Follow README.md. Validation checks the saved observations and calculations, not an independent retraining. The two local families and two hosted families reduce dependence on a single model. They cannot establish generality. Qwen appears in both arms with different checkpoints. Never pool these arms as one estimate.

**Application framing.** A compact research question is “When does a model's ability to reject a false answer transfer to its ability to produce a correct one from the same evidence?” The current study motivates that question. It does not prove that shared pretraining makes independent verification impossible.
