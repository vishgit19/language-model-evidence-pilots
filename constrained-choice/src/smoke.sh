set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
PY="${PYTHON:-python}"
export PYTHONPATH=src HF_HUB_OFFLINE=1
$PY src/build_items.py data/raw/swissmetro.dat data/items.json
sha256sum data/items.json
$PY src/show_examples.py data/items.json
$PY src/run_choice.py --model Qwen/Qwen2.5-1.5B-Instruct --split dev --limit 3 --out results/smoke_qwen
head -3 results/smoke_qwen/rows.jsonl
