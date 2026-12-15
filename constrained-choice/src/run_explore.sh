cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
"${PYTHON:-python}" src/explore.py data/raw/swissmetro.dat
