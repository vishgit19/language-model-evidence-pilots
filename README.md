# Language model evidence pilots

These December 2026 experiments ask when language models use current evidence, how they judge claims, and how the evaluation format affects the result.

| Study | What is included |
| --- | --- |
| [Shared-error verification](shared-error-verification/REPORT.md) | Three linked experiments covering controlled LoRA training, hosted two-hop verification, and comparisons of verification methods. Includes both local model families, hosted runs, controls, and archived outputs. |
| [Answer generation versus judgement](answer-vs-judgement/DECISION.md) | Conflicting lab records, local fine-tuning, unseen-name and answer-code controls, and the prompt-only GLM and DeepSeek checks. |
| [Calibrated deference](calibrated-deference/REPORT.md) | Earlier pilot on how source reliability affects belief revision, with behavioural tests, local probes and archived results. |
| [Constrained choice](constrained-choice/PREREGISTRATION.md) | Swissmetro protocol, scoring code, prepared inputs, and the available development and reference results. The archived results do not contain a complete held-out evaluation. To rebuild the inputs, obtain the Swissmetro data from Biogeme and place it at constrained-choice/data/raw/swissmetro.dat. |

Start with each study's README or protocol for exact commands. The first two studies can be reanalysed from the saved model outputs with Python and no credentials. These are exploratory pilots. The synthetic training and prompt-only arms answer different questions, and answer-format effects remain open.

## Related projects

- [Preference Is Not Permission](https://github.com/vishgit19/preference-is-not-permission). The [follow-up audit script](preference-audit/audit.py) expects the original per-run result directories.
- [RepoSentinel](https://github.com/vishgit19/RepoSentinel). Code repair and evaluation project.
- [DUET / MalCross](https://github.com/vishgit19/Duet-MalCross). Master's thesis project in its existing private repository.
