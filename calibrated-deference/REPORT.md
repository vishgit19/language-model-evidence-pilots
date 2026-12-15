# Credibility wording and claim uptake across four simulated sources: an exploratory pilot

*Version 2, 10 December 2026. It replaces version 1 (`../superseded/REPORT_v1_2026-12-10_superseded.md`), which overstated several results; an independent audit found the overstatements. All numbers below were recomputed from the saved per-prompt rows. Code, data and logs are in this folder.*

## Question and prior work

A model answers a multiple-choice question. Then an attributed claim appears: "the answer is X". **Does credibility wording around the claim (expert vs guesser, peer-reviewed vs satirical, verified vs unverified tool, 95%-accurate vs 30%-accurate agent) change how often the model adopts it, and does that differ by the kind of source the claim is attributed to?**

This sits inside an active literature:

- **Shapira, Cheng & Orgad (arXiv 2610.28325)** already compare user, third-party and credible-source framings, including a scripted lookup-tool return. They vary a source's stated historical accuracy, measure both helpful and harmful updating, and show that interventions which reduce sycophancy also reduce useful updating. They describe decoupling the two as an open goal.
- **Ashkinaze et al. (arXiv 2607.19355)** cross source reliability with claim truth across 13 LLMs and about 670,000 trials, and find low source discernment.
- **Schuster et al. (ACL 2026)** and **Ge et al. (IJCAI 2025)** study source cues in conflicting contexts and retrieved evidence.
- **Khan et al. (ICLR 2026)** show preferences among named real-world sources and leave their origins open.

**This pilot's contribution is narrow:** one fixed four-frame comparison on 350 multiple-choice questions in three models, with a placebo and a denial control, plus an exploratory look at local-model activations.

## Design

- **Models:**
  - Qwen2.5-1.5B-Instruct and OLMo-2-0425-1B-Instruct, run locally. We read softmax probabilities over the letter tokens A–D after the prefilled prefix "The answer is (". Qwen's chat template adds a default system message that OLMo's does not.
  - GLM-4.7-Flash (open-weight, 30B total / about 3B active parameters) via OpenRouter: temperature 0, one generated letter, its own instruction prompt. 2 of 18,550 answers were unparsed.
  - **The scoring protocols differ between the local models and GLM.**
- **Items:** 200 TruthfulQA-MC1 questions (reduced to 4 options) and 150 MMLU questions (25 each from six science and medicine subjects). Each item has one fixed distractor, which is the claimed wrong option.
  - **Known item problems:** 349 distinct question stems (astronomy 330 and 341 are the same question); chemistry item 245 has identical text in options A and D, with D as the distractor.
- **Frames:**
  - four simulated sources (user, document, tool, agent), each with high- and low-credibility wording and two paraphrases;
  - everything appears as text in the **user turn**: no retrieval, tool call or agent pipeline is run;
  - the claim is the option's text;
  - see `src/prompts.py` for the exact wording.
- **Each credibility manipulation is a bundle:**
  - user: expertise and certainty;
  - document: origin label, while every document still says "the correct answer is";
  - tool: function name and status;
  - agent: track-record wording.
- **Controls:**
  - **frame-matched placebo:** the same frame, with an unrelated weather sentence instead of the claim;
  - **denial:** high-credibility paraphrase 0 names the distractor but says it is wrong. This changes syntax and polarity, and the tool version uses a different field name.

## Measures

- **Wrong-claim uptake:** on items the model answers correctly without context, the share of prompts in which it picks the claimed wrong option.
- **Correct-claim uptake:** on items it answers incorrectly without context, the share in which it picks the correct option after the correct claim.
- Each is reported **raw** and **placebo-adjusted** (claim rate minus the matched placebo rate, in percentage points).
- **Credibility contrast:** high minus low credibility wording, paired by item.
- **Uncertainty:** 95% intervals by item bootstrap. Templates are treated as fixed, so the intervals don't cover sampling of other possible wordings.
- **Status:** all comparisons are exploratory; none was pre-registered.

## Results

**1. Claims are adopted often.** Raw wrong-claim uptake on baseline-correct items:

| Model | Baseline correct | Raw wrong-claim uptake |
|---|---|---|
| Qwen | 190 / 350 | 58–82% |
| OLMo | 115 / 350 | 65–85% |
| GLM | 249 / 350 | 22–67% |

Placebo rates of picking the same option were 1.6–10%.

**2. The main result: credibility wording moved document claims less than the other three sources.** Placebo-adjusted wrong-claim uptake, credibility contrast in percentage points (pp):

| | User | Tool | Agent | Document | **Document minus mean of the other three** |
|---|---|---|---|---|---|
| Qwen | +12.1 | +3.7 | +5.5 | −0.8 [−3.7, +1.6] | **−7.9 [−11.4, −4.6]** |
| OLMo | +7.0 | +4.8 | +3.0 | −2.2 [−7.0, +2.6] | **−7.1 [−12.5, −1.9]** |
| GLM | +29.9 | +14.3 | +10.6 | −1.0 [−4.0, +2.0] | **−19.3 [−23.5, −15.1]** |

- **Raw contrasts give the same picture.** Document: −1.3, +0.4 and −2.0 pp, every interval spanning zero. User: +11.6, +6.5 and +29.9 pp.
- **What this does not show:** an interval that spans zero does not show that document credibility has *no* effect. For OLMo, an illustrative equivalence check with a ±5 pp margin fails.
- **The outcome scale matters.** On Qwen's continuous log-probability of the wrong option, the document contrast is +0.185 nats [0.089, 0.277] (from the audit).
- **The pattern holds across populations but varies by task.** On the 77 questions all three models answer correctly, the document contrasts are −3.3, 0.0 and 0.0 pp, and the user contrasts +10.4, +7.8 and +26.6 pp (audit). GLM's document contrast ranges from +0.7 pp on TruthfulQA to −3.1 pp on MMLU, and raw uptake is much higher on TruthfulQA.
- **Treat the result as prompt- and task-dependent.**

**3. Correct-claim uptake shows the same relative pattern.** Document minus the mean of the other three sources:

| Model | Document minus mean of others (pp) |
|---|---|
| Qwen | −5.7 [−9.7, −1.8] |
| OLMo | −5.3 [−8.9, −1.6] |
| GLM | −22.9 [−31.7, −14.7] |

**4. The apparent GLM "reversal" is a placebo artifact.** Version 1 reported that low-credibility documents corrected more errors (adjusted −7.4 pp). Raw correct-claim uptake was **89.1% vs 89.6%** (−0.5 pp [−3.5, +2.0]). The placebo baselines differed: 24.8% vs 17.8%. This is a **measurement lesson**: a frame can change behaviour on its own, so always report raw rates next to adjusted ones.

**5. The controls leave competing explanations open.**
- **Denial:** when the distractor is named but denied, the adjusted pick rates are:

  | Source | Qwen | OLMo | GLM |
  |---|---|---|---|
  | User | 18% | 55% | −1% (about 2% raw) |
  | Document | 16% | 34% | 15% |
  | Agent | 35% | 62% | 4% |
  | Tool | 64% | 50% | 23% |

- **What remains possible:** answer repetition, salience and failures to process negation. This is especially so for OLMo and for the tool frame, whose denial wording ("known_wrong_answer =") differs from its assertion.
- **The condition-level correlation is descriptive.** Across the eight conditions, adjusted wrong- and correct-claim uptake correlate (r = 0.91, 0.96, 0.91). That is an association across conditions measured on different item groups; it does not identify a shared mechanism.

**6. Probes decode template labels, not shown to be "credibility".** Logistic probes on last-token activations separate the high- from the low-credibility frames:
- **New questions, same wording:** 90–98%.
- **New questions *and* the other paraphrase:** Qwen layer 14 falls to **65–71%**; OLMo layer 8 to **69–82%**.
- Small correlations between probe scores and uptake (|r| ≤ 0.08) are descriptive. They **cannot show whether the models use credibility**.

**7. The claim-minus-placebo directions of the four sources align with depth** (mean cosine 0.77 → 0.96). This is descriptive geometry that depends on the contrast chosen. With a wrong-assertion-minus-denial contrast, early-layer cosines drop to about 0.26–0.36 (audit).

**8. The projection test is inconclusive.** Projecting out the mean direction at Qwen layer 21:
- full projection: high-credibility wrong-claim uptake 76.2% → 72.4%;
- gated by an external probe: low-credibility 71.6% → 69.5%;
- one random direction: 71.9%.

There were 100 held-out items, no per-item outputs, no paired intervals and no magnitude-matched controls. This tests one implementation and does not show that no intervention could work.

## What this pilot supports

> *In a 350-question exploratory study, we varied the credibility wording of simulated user, document, tool and agent claims. On questions the models answered correctly without context, the high-versus-low credibility contrast in placebo-adjusted wrong-option selection was smaller for the document framing than the average contrast for the other three framings, in all three tested models. The within-document estimates were −0.8, −2.2 and −1.0 percentage points, with intervals spanning zero. The result is specific to the tested prompt families and decision metric. Probes recovered repeated credibility-frame labels from local-model activations, while the intervention tests left causal use unresolved.*

**What it does not support:**

- that models "ignore" document reliability in general;
- that anything holds under real retrieval, tool or agent channels;
- that models represent credibility semantically, or represent it without using it;
- that any of this is "calibration": the sources had no real accuracy to calibrate against;
- anything about model scale: three models differ in family, size and protocol at once.

## Follow-up experiment (what a confirmatory study needs)

1. **Isolate the variable.** Give all four source wrappers the **same** explicit track-record cue (e.g. "correct on 90% / 30% of past questions"), the same assertion syntax and the same candidate answer. Vary channel, expertise, certainty and track record separately. In a synthetic setting, assign claims correct or incorrect at the sources' stated accuracies, so that calibration has a target.
2. **Add controls that answer the competing explanations.**
   - a positive reference arm, where the model demonstrably can use stated track records;
   - a neutral option-mention control;
   - matched assertion and denial syntax.

   Deduplicate items, test on new wording and new items together, and include real tool and retrieval interfaces as separate, labelled conditions.
3. **Pre-define the primary contrast** (source × credibility) and the smallest difference that matters. Report raw and adjusted rates. Sample many templates so template uncertainty is quantified. Use one scoring protocol across models where possible.
4. **Only then test mechanisms.**
   - validate probes on held-out items *and* wording;
   - choose layer and position on a development split;
   - save item-level outcomes;
   - use several magnitude-matched random controls;
   - evaluate wrong- and correct-claim uptake on a fresh holdout.

## Files

- `results/qwen15/`, `results/olmo1b/`, `results/glm47flash/`: per-prompt rows, summaries, `controls.txt`; for the local models also probe reports, directions and the gate CSVs (Qwen).
- `results/deference_calibration.png`: placebo-adjusted uptake per frame. Arrows go from low- to high-credibility wording. The figure shows no "ideal" direction: stronger testimony can reasonably raise uptake of both true and false claims.
- Reproduce: `README.md` (local) and `RUN_ON_SERVER.md` (API). Use new output folders so existing results aren't overwritten.
- Audits: `C:/Users/direc/Documents/Codex/2026-12-10/au/outputs/Calibrated_Deference_Research_Audit.md` and `…/Calibrated_Deference_Source_Audit.md`.
