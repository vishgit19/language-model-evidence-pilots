set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
"${PYTHON:-python}" src/reference.py data/raw/swissmetro.dat data/items.json results/reference.json
