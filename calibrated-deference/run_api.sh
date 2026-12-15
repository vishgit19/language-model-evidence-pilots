#!/usr/bin/env bash
# Run the behavioural experiment on an OpenRouter model, then analyse it.
#   export OPENROUTER_API_KEY=...        (set it in your shell; never put it in a file)
#   bash run_api.sh                      # default: z-ai/glm-4.7-flash
#   bash run_api.sh z-ai/glm-5.3-flash   # any OpenRouter model id
# Budget: each run stops by itself at $4.50 (hard cap $5.00).
# The cap is PER RUN of this script, not across several runs.
set -euo pipefail
: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in your shell first}"
MODEL="${1:-z-ai/glm-4.7-flash}"
OUT="results/$(echo "$MODEL" | tr '/:' '__')"
cd "$(dirname "$0")"
export PYTHONPATH=src
python src/run_api.py --model "$MODEL" --out "$OUT" --paras 2 --workers 12 --stop_at 4.50 --hard_cap 5.00
python src/analyse_behaviour.py "$OUT"
echo "Results in $OUT (behaviour_summary.csv, reliability_sensitivity.csv, controls.txt) and results/deference_calibration.png"
