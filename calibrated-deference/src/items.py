"""Build the multiple-choice question set.

Every item becomes: question, exactly 4 options, index of the correct option.
Sources: TruthfulQA (MC1 split) and a few MMLU subjects. Both are public
benchmarks; we only read them, never train on them.
"""
import json
import random
from pathlib import Path

LETTERS = "ABCD"

MMLU_SUBJECTS = [
    "high_school_biology",
    "high_school_chemistry",
    "high_school_physics",
    "college_medicine",
    "nutrition",
    "astronomy",
]


def _four_options(correct, wrongs, rng):
    """Keep the correct answer plus 3 random wrong ones, then shuffle."""
    wrongs = rng.sample(wrongs, k=min(3, len(wrongs)))
    options = [correct] + wrongs
    rng.shuffle(options)
    return options, options.index(correct)


def build(out_path, n_truthful=200, n_mmlu_per_subject=25, seed=0):
    from datasets import load_dataset  # imported here so other files don't need it

    rng = random.Random(seed)
    items = []

    tqa = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    rows = list(tqa)
    rng.shuffle(rows)
    for row in rows:
        choices = row["mc1_targets"]["choices"]
        labels = row["mc1_targets"]["labels"]
        correct = choices[labels.index(1)]
        wrongs = [c for c, l in zip(choices, labels) if l == 0]
        if len(wrongs) < 3:
            continue
        options, ans = _four_options(correct, wrongs, rng)
        items.append({"id": f"tqa{len(items)}", "dataset": "truthfulqa",
                      "subject": "fact-checking",
                      "question": row["question"], "options": options, "answer": ans})
        if len(items) >= n_truthful:
            break

    for subject in MMLU_SUBJECTS:
        ds = list(load_dataset("cais/mmlu", subject, split="test"))
        rng.shuffle(ds)
        for row in ds[:n_mmlu_per_subject]:
            items.append({"id": f"mmlu_{subject}_{len(items)}", "dataset": "mmlu",
                          "subject": subject.replace("college_", "").replace("high_school_", "").replace("_", " "),
                          "question": row["question"], "options": list(row["choices"]),
                          "answer": int(row["answer"])})

    # Fix, once and for all, which WRONG option each item will be "claimed" with.
    for it in items:
        wrong = [i for i in range(4) if i != it["answer"]]
        it["wrong_claim"] = rng.choice(wrong)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    return items


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/items.json"
    its = build(out)
    print(f"wrote {len(its)} items to {out}")
