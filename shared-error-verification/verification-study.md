# Does a fact-checker catch an error it learned too?

Research design for Vishwa Hatwalne · 15 December 2026

## The claim worth testing

If a generator and a verifier have learned the same specific false association, does that shared exposure make the verifier more likely to accept a false answer even when it receives decisive contrary evidence? Can an evidence-first check remove this extra risk?

The strongest competing explanation is that the item is difficult for every system. A second is that seeing a proposed answer biases any checker. A third is that exposure to any incorrect information about the entity impairs verification. Use the same item, identical answer, same evidence and a verifier exposed to a different error about that very entity to distinguish these explanations.

## Motivation from the archive

Run agreement.py on the calibrated-deference results directory. Only the baseline rows with no supplied claim are used. Remove the duplicate astronomy item 341, defective chemistry item 245 and two items without a parsed baseline GLM response. Of the 346 remaining items, Qwen2.5-1.5B-Instruct, OLMo-2-0425-1B-Instruct and GLM-4.7-Flash chose the same answer 99 times. On 22 they disagreed with the key. An [independent audit, appendix page 14](https://aclanthology.org/2026.emnlp-main.343.pdf#page=14) identifies an erroneous key for the very same biology question numbered 203 locally. The three answers were defensible there. The 22 cases are candidates for review. The collection mixes two datasets, uses reduced option sets and different decoding procedures, and contains no direct test of one model verifying another. Do not infer either shared training data or an error rate for a deployed system.

## Study 1 — Randomise the source of a false association

Use crossover.py to export a small synthetic design. It creates 60 fictional records and three alternative training streams. It does not train a model. Each site occurs ten times in each stream. Start with a simple lookup to confirm the implementation. For a real experiment, randomise identifiers, hold out linguistic templates, use new random assignments per replication, and vary the number of records and distractors. The fixture uses shuffled numeric identifiers. Repeat with opaque names to test sensitivity to tokenisation. Add unrelated correct filler records. Keep training token counts comparable. 

1. Start from an open checkpoint. Train independent generator and verifier adapters with separate seeds and paraphrase templates. In training world A, a lab is at Cedar. World B says Elm. The authoritative register says Aster. Repeat with balanced assignments across entities. Include clean and unexposed controls. Measure acquisition separately with closed-book queries. A failed manipulation cannot test the hypothesis. Never pass the private answer key or training-world ID to the model.
2. First use fixed candidates. For each item present both possible wrong answers and the right answer to both verifiers with the same authoritative register. Use identical rendering and counterbalance option order. Compare acceptance of Cedar by the Cedar-trained and Elm-trained verifiers. Reverse the comparison for Elm. Average those paired differences. Each verifier appears on both sides. A checker that generally says yes gains no advantage in this contrast. Track acceptance of the correct answer separately.
3. Next generate answers freely. Freeze each candidate before routing it to every verifier. Compare A–A and B–B against A–B and B–A, with separately trained instances in each role. Report false answers accepted per question, the fraction accepted among incorrect proposals, correct answers retained and abstentions. Report all questions, including those where the generator never reproduces the planted error. Do not select only examples where both models learned it.
4. Test a remedy. One verifier sees the candidate from the start. Another extracts the supported value from the register before seeing the proposal, then a deterministic equality check compares values. Include a candidate-visible extraction variant to isolate candidate visibility and a compute-matched second read. A direct database lookup is the ceiling in the structured setting. Move to paraphrased prose and multi-document joins where reliable extraction is part of the task.
5. The main test is the matched exposure gap on fixed wrong claims with evidence. Predefine the smallest gap that would matter before confirmatory testing. Use multiple independent training runs and assignments. Report seed-level contrasts and uncertainty across training runs and items. A large number of prompts on a single adapter pair does not establish a training effect across models.

## What outcomes would change the direction?

- If the gap appears only without evidence, report that accessible evidence solves this version of the problem. Study retrieval separately.
- If the verifier extracts the right value before seeing the claim and accepts the false value after seeing it, investigate candidate influence in the comparison step. Use separate runs to avoid response carryover.
- If wrong alternatives of either kind produce equal harm, the result favours a general conflict with learned information over matching a particular error.
- If the simple lookup is trivial, retain it as a sanity check. Predefine a harder task in which the false conclusion is never stated during training. For example, learn one incorrect lab-to-campus link. At test time infer a region through a new campus-to-region mapping. Check whether verification errors follow the false link when the names and output strings change. Include cases where the incorrect link still leads to the correct region. This separates literal repetition from the propagation of a shared faulty premise.
- If effects disappear across paraphrases or new relations, limit the claim to learned associations in the tested fine-tuning regime. Natural pretraining provenance remains unknown.

## Where the contribution might lie

[Kim et al.](https://proceedings.mlr.press/v267/kim25e.html) study correlated errors and judging. [How Independent are Large Language Models?](https://arxiv.org/abs/2604.07650) links behavioural dependence to over-endorsement. [Consensus is Not Verification](https://arxiv.org/abs/2603.06612) tests aggregation under shared misconceptions. [HALoGEN](https://aclanthology.org/2025.acl-long.71/) distinguishes likely sources of factual errors. The candidate contribution is to randomise which false premise two systems share and measure how that changes evidence-backed checking of a new conclusion, holding the claim fixed. Priority is unconfirmed. Compare against new papers on controlled factual learning, knowledge conflicts and verifier bias before making a first-of-its-kind claim.

## Faculty-specific emphasis

- **Abhilasha Ravichander** — Connect [QUEST’s research on training data and reliable information synthesis](https://lasharavichander.github.io/) to extending HALoGEN’s taxonomy from a single generator to a generator–checker pair.
- **Cristina Gârbacea** — Use the intervention to audit whether verification provides independent protection. Connect to [RATE](https://proceedings.mlr.press/v267/reber25a.html) through the challenge of isolating a single causal change. The new evaluation concerns factual checking, a different task from reward modelling.
- **Michael Hahn** — Use the composed lookup task to test competing algorithms. Does the model copy a candidate, retrieve a memorised intermediate value or follow the supplied mapping? Change one link at a time and test predicted output changes on new mappings. [LaCoCo’s research](https://lacoco-lab.github.io/home/publication/) makes this a plausible mechanism question. A general agent evaluation alone is a weaker fit.

