cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
for r in "$@"; do "${PYTHON:-python}" src/analyse.py results/$r; echo; done
