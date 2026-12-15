# Does a fact-checker catch an error it learned too?

Private pilot · 15 December 2026. Start with REPORT.md. PLAN.md, ADDENDUM.md and ORDER.md describe the main design, additional family and exploratory follow-up. Hashes document the copies used here. These are local files, not a time-stamped registry.

## Verify the archived results without a GPU, network or key

Open a terminal in this directory. Python 3.8+ suffices for the analysis.

```bash
python analyse.py
python validate.py
```

The first script regenerates paired.csv and summary.csv. The second checks the plans, balanced assignments, model identities, complete prompt grid, parsed answers, probability sums, and independent counts of the main decisions. It generates cross_model.csv, conditional_intervals.csv and order_results.csv. The api.sha256 entry for hosted.py refers to hosted_original.py, the copy before the extra batch. The current hosted.py accepts the longer job list and uses a completion check compatible with that batch. The two scripts share design.py, so this is not an independent replication of the research.

## Rerun training in WSL

The original run used WSL, an RTX 4050 Laptop GPU with 6 GB memory, PyTorch 2.7.1+cu126, transformers 4.57.6 and BF16. Use a CUDA-enabled Python environment. The original checkpoints were already cached in WSL. Run sequentially, since both models together would exceed the available memory. To use the resulting runs for the analysis, use a fresh copy without the archived results and qwen folders and set --out to results and qwen respectively. To download missing public weights, omit --offline. No API is used in this step.

```bash
export USE_TF=0
python local.py --offline --out new-olmo
python local.py --offline --model Qwen/Qwen2.5-1.5B-Instruct --out new-qwen
```

Checkpoint revisions are recorded in the JSON files. The script uses the current local snapshot by default. It does not force bitwise determinism. Use --save-adapters for optional weight files. The archived runs keep prompt-level scores, seeds and code rather than checkpoints. The plain text prompts are scored by conditional next-token probabilities over A–D or Yes/No, not unconstrained generation. The loss is four-way cross-entropy over site labels. All model weights are frozen except custom rank-16 LoRA updates in the last eight blocks on query, value, attention output and MLP down projections. Scaling is 2. Each fit uses 36 updates, 24 examples per batch drawn from 96 examples, AdamW at 0.00055 and gradient clipping at 1. Only the development run used 80 updates and both hops. Seed 71 is excluded from all reported tests. --both-hops is an optional unreported local extension.

## Hosted runs

The archive already contains paid responses. No API interaction is needed to verify them. To rerun, use a separate working copy without the api folder, with hosted.py, design.py and order.py present.

```bash
python hosted.py --dry
python hosted.py
python order.py
```

Enter an OpenRouter key at the hidden terminal prompt, or set OPENROUTER_API_KEY securely in the environment. The runner permits only the two listed model IDs. It checks pricing and requests provider limits in dollars per million tokens, with 12 maximum completion tokens. It stops dispatching at 1,900 logged attempts or $0.15 reported response cost. In-flight calls and errors can make accounting imperfect. A provider-side spending cap is advisable. Never put keys in a notebook or archive. Only synthetic task text is sent. Requests are interleaved within each batch. order.py reuses the main ledger and adds the 288 order checks. Results may change as providers change. Development seed 71 is not sent.

## Reading the data

- results and qwen contain the local run JSONs. Each file corresponds to one seed and role. A and B have different false facts, T has correct facts, base is unchanged, GA and GB are separately trained generators. Their seeds and adapters differ from the judges'. They share a checkpoint and training templates.
- api/responses.jsonl contains raw completions and metadata. requests.jsonl tracks attempted calls. A separate earlier-directory question supplies generator outputs. Reusing the full grid of verifier answers for every candidate lets us pair different generators and verifiers without calling the API again.
- paired.csv uses two directions per entity. shared is acceptance of the false claim supported by that world's prior. different holds this claim fixed and changes the verifier world. correct is acceptance of a true claim. unused is acceptance of the remaining false choice. generated_shared and generated_different restrict to incorrect generated claims. Generator accuracy here is measured against the earlier directory, which intentionally contradicts the current one.
- summary.csv contains means on a 0–1 scale alongside valid counts. A gap uses matched complete pairs. Marginal rates can use different denominators. A positive gap means higher acceptance under matched exposure. Blind, intermediate and lookup use one extracted value per world for multiple comparisons. The baseline uses no prior and the same correct check is reused across both directions. Counts are not independent trials.
- Intervals resample entities within each seed, keeping both directions together, with 10,000 bootstrap draws. They describe sensitivity to the sampled items with the models held fixed. They do not quantify uncertainty across checkpoints, adapter training, providers or real deployments.
- Hosted response parser accepts only the expected label after case, whitespace, full-stop and asterisk normalization. It does not infer a verdict from explanations. Missing outputs are never scored as rejections.
- SHA256SUMS covers the bundled contents before extraction. It can be checked using sha256sum -c SHA256SUMS in WSL before regenerating outputs.
