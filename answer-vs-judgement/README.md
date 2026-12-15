# Verification direction check · 15 December 2026

A small decision pilot. See DECISION.md for the recommendation. All examples are fictional. To check the saved data without WSL, network or credentials, run these commands from this directory with Python 3.9 or later.

```bash
python score.py
python controls_score.py
python individual.py
```

Files results.csv and paired.csv use complete sets of six outputs per entity, order and task depth. A judgement passes only if the model accepts the correct claim AND rejects the planted false claim. When testing J/K codes the same rule applies. A complete failure on this metric can occur when a system always gives the same answer. The binary selection prompt shows both options. Its information differs from the prompt asking for a single campus without choices. individual.csv uses each method’s own valid responses instead. Output counts need not match across these two analyses. acquisition.csv checks learned associations without the current register. controls.csv compares original and alternative prompts with either trained or unseen entities, using a fixed set of eight possible output letters. Its old_letter column is a matched reference letter for unseen entities, which had no training association.

### Local runs
Use PyTorch 2.7.1 with CUDA 12.6 and transformers 4.57.6 in WSL. An RTX 4050 Laptop GPU with 6 GB memory was used. Run only on a separate copy to avoid overwriting the archived scores. The original weights were already cached in WSL. Model revisions are in the result files. Remove --offline if the public model files are missing. No adapter checkpoints are needed for reanalysis.

```bash
export USE_TF=0
for m in olmo qwen; do
  model=allenai/OLMo-2-0425-1B-Instruct
  if [ "$m" = qwen ]; then model=Qwen/Qwen2.5-1.5B-Instruct; fi
  python local.py --offline --model "$model" --out "$m"
  python longer.py --offline --steps 180 --model "$model" --out "${m}180"
  python controls.py --offline --model "$model" --out "${m}_control"
done
```

A separate LoRA is fitted per training objective from the same starting model. Generation training uses four sentence patterns per entity. The yes/no condition repeats the positive claim three times and has three distinct incorrect sites per entity. The fixed step count is not an acquisition match. The extended judge condition is exploratory and has five times the main training updates. Its recall checks reuse the training format. The local evaluation ranks individual token logits restricted to the listed answer vocabulary. None of these checks measure free-form conversation.

### Hosted runs
OpenRouter models are pinned by model ID. Requests use temperature zero and are shuffled. GLM requires reasoning on this endpoint, so it ran with low reasoning effort. DeepSeek used its provider default. Only synthetic task text is sent. Provider routing can vary. The earlier and current records are both in the prompt and their order is counterbalanced. The hosted runs test conflicts in the prompt only.

To rerun on a clean copy without the api folder, first run python hosted.py --dry and then python hosted.py. The script accepts an environment variable or hidden terminal input. It has a conservative stop on reported cost and attempts. Do not share tokens or enter them into scripts. The first two GLM configuration attempts returned HTTP 400 before any valid response. They are present only in the attempts ledger. The rate limits and max prices in the script describe this pilot. Answer parsing is strict.

PLAN.md records the initial goal. The 180-step judgement fit and alphabet/name controls were added after seeing the initial acquisition and baseline failures. The follow-up control uses the same item seed 619 and a second seed 821. These are exploratory checks for a decision, not a claim of publication priority.

[Five-set follow-up with first-token scoring, code and saved results](five-set-rerun/README.md)
