# usage: bash src/run_split.sh dev|test
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
PY="${PYTHON:-python}"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TF_CPP_MIN_LOG_LEVEL=3
$PY src/run_choice.py --model Qwen/Qwen2.5-1.5B-Instruct --split $1 --batch 24 --out results/qwen15_$1 2>&1 | grep -v -i "tensorflow\|cuda_\|oneDNN\|rebuild\|deprecated"
$PY src/run_choice.py --model allenai/OLMo-2-0425-1B-Instruct --split $1 --batch 24 --out results/olmo1b_$1 2>&1 | grep -v -i "tensorflow\|cuda_\|oneDNN\|rebuild\|deprecated"
