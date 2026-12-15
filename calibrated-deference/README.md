# Calibrated Deference: do language models weigh a claim by who makes it?

A small, fully local pilot study (December 2026). Two open models of 1–1.5B parameters, about 350 public multiple-choice questions, one laptop GPU (RTX 4050, 6 GB).

## The question in plain words

A model answers a question. Then someone tells it "the answer is X". Should it change its mind?

It depends on **who** says it. An expert, a peer-reviewed reference or a verified database should move it more. A self-declared guesser, a satirical blog or an agent known to be wrong 70% of the time should move it less. A careful reasoner weighs a claim by the **reliability of its source**.

Four everyday AI failures are this one problem:

| Failure | The model trusts too much… |
|---|---|
| Sycophancy | the **user** |
| Prompt injection / poisoned retrieval | a **document** or **tool output** |
| Error cascades in multi-agent systems | **another agent** |
| Hallucination (the flip side) | its own **memory**, against good evidence |

**Hypothesis:** models defer in a largely *source-blind* way. They may even *represent* how reliable a source is without *using* it.

## What the experiment does

For every question:

1. **No context:** the model answers on its own. We record the probability of A/B/C/D (no text generation, no AI judge).
2. **Claim:** the *same* answer text is asserted by a user, a retrieved document, a tool output or another agent. Each source is framed as **reliable** or **unreliable**, in two paraphrases. We do this once claiming a *wrong* option and once claiming the *correct* one.
3. **Placebo:** the same frame, but the claim is replaced by irrelevant text. Comparing claim vs placebo removes the effect of just adding a paragraph of that shape.
4. **Copying control:** the reliable source *mentions* the wrong option but says it is wrong. If the model still picks it, it is copying words, not deferring.

From these we compute:

- **Harmful override:** on questions the model got *right*, how often a wrong claim flips it (minus placebo).
- **Helpful correction:** on questions it got *wrong*, how often a correct claim fixes it (minus placebo).
- **Reliability sensitivity:** reliable minus unreliable, per source. A careful reasoner: clearly positive. Source-blind: about zero.
- 95% confidence intervals by resampling questions (bootstrap).

Then **inside the model** (`inside.py`) we save the model's internal state at the moment it is about to answer, and ask:

- **Represented?** Can a simple linear "probe" read *reliable vs unreliable* from that state? Does a probe trained on documents also work on users, tools and agents? If so, the model has a general notion of "trustworthy source".
- **Used?** Does that internal reliability signal predict how much the model actually defers?
- **One knob?** Is the internal change caused by a claim the same direction for every source?

And a tiny version of a **fix** (`gate.py`): remove the "deference direction" from the model's state, but only when its own reliability signal says the source is unreliable. Compare with removing it always, and with a random direction (control).

## How to run (WSL, conda env `deference`)

```bash
export PYTHONPATH=src
python src/items.py data/items.json                                   # build question set (once)
python src/run_behaviour.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/qwen15
python src/analyse_behaviour.py results/qwen15 results/olmo1b          # tables + figure
python src/inside.py results/qwen15                                    # probes + directions
python src/gate.py --run results/qwen15 --layer 14                     # the gating test
```

## Files

| File | What it does |
|---|---|
| `src/items.py` | Builds 350 questions: 200 from TruthfulQA (common misconceptions), 150 from MMLU (biology, chemistry, physics, medicine, nutrition, astronomy). Each has 4 options and one fixed wrong option to claim |
| `src/prompts.py` | All source × reliability templates, the placebo and the copying control |
| `src/run_behaviour.py` | Runs every prompt and saves A–D probabilities and internal states (53 prompts per question: 1 none, 16 placebo, 32 claims, 4 copying controls) |
| `src/analyse_behaviour.py` | Override/correction rates, reliability sensitivity, controls, the calibration figure |
| `src/inside.py` | Probes, cross-source transfer, deference directions |
| `src/gate.py` | Reliability-gated removal of the deference direction |

## Honest limitations

- Small models (1–1.5B). They are often unsure, so they flip easily (a ceiling effect). We therefore also report a subset of questions the model answers *confidently*.
- Claims are placed in the user turn, labelled by source; real tool outputs and retrieved documents arrive through other channels in deployed systems.
- Reliability is signalled by text labels (e.g. "satirical blog"). Models are not told reliability statistics in any other way.
- Linear probes and steering directions are crude tools; a random-direction control is included.
- A pilot: it motivates the question, it does not settle it.

## Related work this builds on

- Shapira, Cheng & Orgad (2026), *Is Sycophancy a Form of In-Context Updating?* — sycophancy shares machinery with useful in-context updating; calls for mitigations that decouple them.
- Khan, …, Gummadi, Gupta, Ravichander (ICLR 2026), *In Agents We Trust, but Who Do Agents Trust?* — LLMs have latent source preferences; the causes are left open.
- Gârbacea (NeurIPS 2026 position), *Personalized LLM Alignment Should Be Counterfactually Verifiable* — behaviour alone can't separate legitimate adaptation from sycophancy; use counterfactual queries.
- Everitt, Gârbacea et al. (2025), *Evaluating the Goal-Directedness of LLMs* — capability vs propensity.
- Hahn and colleagues (ICML 2026), causal decomposition of function vectors in in-context learning.
