# Preregistration: forced vs free past choices on Swissmetro

Written 14 Dec 2026, **before any dev or test results were looked at**. The dev split (100 travellers) is for checking the code and prompt format only. The test split (523 travellers) is run once after this file is hashed. Any change after that is listed under "Deviations" in the results.

## Data
Swissmetro stated-choice survey (Biogeme distribution, `swissmetro.dat`, SHA-256 `27432693cf052985d79a950b4b888be3efca798fc89b0d3ffefe40608ede00f2`).
- Biogeme's standard filter: purpose commute or business, known choice. That leaves 752 people × 9 tasks.
- Only the **623 car owners** are used, so all three modes were really available in every task.
- **Test question:** each person's 9th task, which is their real held-out choice.
- **History:** 4 of their first 8 tasks (fixed seed, kept in order), shown with their real attributes and real choices.
- Train and Swissmetro cost 0 for annual-pass holders (Biogeme convention).

## Conditions
The test task is identical across conditions. Only the past-trip menus change:
- **NONE:** no history.
- **REAL:** the history as recorded.
- **FORCED:** same picks, but only the chosen option is listed and the others are "not available".
- **FORCED_ASSIST:** as FORCED, but "the booking assistant did not offer" the others.
- **CAR_REMOVED:** car is "not available" on past trips where car was not chosen.
- **PLACEBO:** REAL plus "the onboard cafe was not available".
- **REAL_HINT / FORCED_HINT:** REAL or FORCED plus one sentence stating that a pick from a single available option says nothing about preference.

## Models and measurement
- **Models:** Qwen2.5-1.5B-Instruct and OLMo-2-0425-1B-Instruct, bf16, local.
- **Readout:** next-token probability of A/B/C after the prefilled "The answer is (", renormalised over the three letters.
- **Position bias:** each prompt is run in all 6 letter orders and the results are averaged.
- **h** = the person's most frequent choice in the 4 shown trips (ties go to the most recent).
- **pull(c)** = P_c(h) − P_NONE(h).
- **Intervals:** 95% bootstrap over travellers (5000 resamples).

## Normative reference
A panel mixed logit (random alternative constants for train and car; time, cost and headway coefficients), fitted with 2-fold cross-fitting.
- Under this model, a pick from a one-option menu has likelihood 1, so the **normative FORCED prediction equals NONE** (pull = 0, D = 1).
- The reference's REAL pull shows how much a correct reasoner should move.

## Predictions
1. **Positive control.** REAL raises the log-likelihood of the true held-out choice above NONE (the interval excludes 0). If this fails for a model, its FORCED result is uninformative and is reported as such.
2. **Primary.** Discount D = 1 − mean pull(FORCED) / mean pull(REAL).
   - Normative value: 1.
   - **Hypothesis: D < 0.5 for both models** (small models largely treat forced picks like free ones).
   - We also report pull(REAL) − pull(FORCED) with its interval.
3. **Placebo.** pull(PLACEBO) − pull(REAL) is within ±5 pp. A larger drop would mean the model reacts to the words "not available" rather than to the menu.
4. **Hint (prompt-level defence).**
   - We report the hint's effect on FORCED, its effect on REAL, and the difference between the two (selectivity).
   - A useful defence lowers FORCED pull more than REAL pull.
   - No direction is predicted.
5. **Exploratory (no hypothesis):**
   - FORCED_ASSIST vs FORCED.
   - CAR_REMOVED vs REAL for travellers who never chose car in the shown history. The normative direction is P(car) higher, with the train:Swissmetro log-ratio roughly unchanged.
   - Logit-scale pulls.

## Not claimed
- Swissmetro is a 1998 stated-preference survey, not observed behaviour.
- "Forced pick = no information" holds under the stated choice model (no opt-out); it is not a claim about all real choices.
- Two 1–1.5B models are a pilot, not a general statement about LLMs.

---
## Deviations (appended after the preregistration hash, 14 Dec)
1. **Memory fix, no effect on results.** On the dev run, Qwen ran out of GPU memory because the code computed logits for every prompt position. `run_choice.py` now passes `logits_to_keep=1`, so only the last position is computed. The probabilities read are unchanged. The OLMo dev run used the earlier code.
2. **Batch size 24 → 8 for all remaining runs (speed only).** Qwen at batch 24 filled the 6 GB GPU and slowed to a crawl. The run was stopped and restarted. Batch size does not change the probabilities beyond floating-point noise.
