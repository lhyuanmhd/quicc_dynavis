#!/usr/bin/env bash
set -euo pipefail

# Activate the Daint plotting environment.
source "${PLOTENV:-$HOME/.venvs/plotenv}/bin/activate"

# Find the checkout relative to this launcher unless REPO is provided.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd -- "$script_dir/../.." && pwd)}"

# By default, run the configured Python script in the current directory.
exec env PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    python "${1:-compare_degree_spectra.py}"
