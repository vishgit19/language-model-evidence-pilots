# Qwen dev (check) -> Qwen test -> OLMo test, batch 8 to stay inside 6 GB VRAM
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTHONPATH=src HF_HUB_OFFLINE=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"
run() { $PY src/run_choice.py --model $1 --split $3 --batch 8 --out results/$2 > results/$2.log 2>&1; echo "$2 exit $? $(tail -1 results/$2.log)"; }
run Qwen/Qwen2.5-1.5B-Instruct qwen15_dev dev
run Qwen/Qwen2.5-1.5B-Instruct qwen15_test test
run allenai/OLMo-2-0425-1B-Instruct olmo1b_test test
