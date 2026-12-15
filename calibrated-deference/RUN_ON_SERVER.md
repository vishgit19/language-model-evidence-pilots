# Running the API experiment on another server

You need Python 3.9 or newer and internet access. No GPU is needed for the API run.

```bash
unzip calibrated-deference.zip && cd calibrated-deference
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-api.txt
export OPENROUTER_API_KEY=sk-or-...      # type it in the shell; don't save it in a file
bash run_api.sh                           # GLM-4.7-Flash, ~18,550 short requests
```

**Cost:** a 58-request test cost $0.0005, so a full run is about $0.15. It took about 1 minute per 1,000 requests with 12 parallel workers.

**Budget guard:** `src/run_api.py` stops by itself at $4.50 per run (hard cap $5.00). It reserves the worst-case cost before every request, sums the cost OpenRouter reports, and checks the key's real usage counter every 200 requests. The cap applies to **one run**. If you run several models, each run gets its own $4.50.

**Other models:** `bash run_api.sh <openrouter-model-id>`, e.g. `z-ai/glm-5.3-flash`. Check the price first; a model with "thinking" that can't be switched off costs more.

**What comes back:**
- `results/<model>/rows.jsonl`: one line per prompt (`pred` = chosen option 0–3, `-1` = unparsed).
- `meta.json`: cost, tokens and unparsed count.
- `behaviour_summary.csv`, `reliability_sensitivity.csv`, `controls.txt`, and the figure `results/deference_calibration.png`.

Send the `results/<model>/` folder back to compare with the local models.

**Notes:**
- API runs give only the chosen letter, not probabilities, so ignore the `logp_shift` columns for API models. The "confident subset" then just means "questions answered correctly without context".
- The local-model scripts (`run_behaviour.py`, `inside.py`, `gate.py`) need a GPU and `requirements-local.txt`.
