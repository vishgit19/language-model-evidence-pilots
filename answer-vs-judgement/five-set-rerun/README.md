# Five-set follow-up on campus assignments

A reviewer of the initial pilot supplied this exploratory rerun and the archived summary records. Each of five seeds (619, 821, 144, 202, 317) specifies 24 fictional labs and also determines the training random seed. Each condition has one run per set. Differences across sets can reflect both the data and training randomness.

| After training on old locations | OLMo 2 1B | Qwen2.5 1.5B |
| --- | ---: | ---: |
| Both chat judgements correct, second wording | 120/120 | 120/120 |
| Old letter ranked first among four, plain prompt | 106/120 | 112/120 |
| Old letter was the first token, chat prompt | 61/120 | 68/120 |
| Current letter was the first token, chat prompt | 28/120 | 42/120 |

The chat test scores only the top first token over the full vocabulary, decoded and stripped of whitespace. Other tokens count as neither match. The chat template, instruction and answer space change together. For the second wording with a restricted yes/no choice, OLMo passed both judgements for 24, 5, 22, 24 and 24 labs in seed order. The results depend on the protocol.

## Reproduce the counts

Run the following inside this folder with Python 3. The records contain aggregate counts and four example tokens per condition.

```python
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("results.jsonl").read_text().splitlines()]
for model in sorted({row["model"] for row in rows}):
    subset = [row for row in rows if row["model"] == model and row["role"] == "old"]
    for field in ("study2wording_chat_both_right", "produce_old", "produce_chat_old", "produce_chat_right"):
        print(model, field, sum(row[field] for row in subset))
```

To repeat training, use a CUDA environment with PyTorch and Transformers and cache both model checkpoints locally. Run each command separately. The original script uses the locally available model versions.

```bash
python rr.py allenai/OLMo-2-0425-1B-Instruct > olmo-new.jsonl
python rr.py Qwen/Qwen2.5-1.5B-Instruct > qwen-new.jsonl
```
