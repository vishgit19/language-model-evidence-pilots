cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
"${PYTHON:-python}" src/analyse.py REF --reference results/reference.json --split $1
