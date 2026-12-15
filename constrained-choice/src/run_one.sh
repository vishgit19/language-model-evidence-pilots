# usage: bash src/run_one.sh MODEL_ID OUTNAME SPLIT
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTHONPATH=src HF_HUB_OFFLINE=1 TF_CPP_MIN_LOG_LEVEL=3
"${PYTHON:-python}" src/run_choice.py --model $1 --split $3 --batch 24 --out results/$2 2>&1 | grep -v -i "tensorflow\|cuda_\|oneDNN\|rebuild\|deprecated"
exit ${PIPESTATUS[0]}
