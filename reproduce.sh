#!/usr/bin/env bash
# Run the tests and every experiment from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg

python -m pip install -r requirements.txt
python -m pytest
for n in 1 2 3 4 5 6; do
    python -m "exp.exp$n"
done
