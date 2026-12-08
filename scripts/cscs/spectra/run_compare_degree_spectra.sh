#!/usr/bin/env bash
set -euo pipefail

# Activate the Daint plotting environment.
source "${PLOTENV:-$HOME/.venvs/plotenv}/bin/activate"

# Find the checkout relative to this launcher unless REPO is provided.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd -- "$script_dir/../../.." && pwd)}"

# Use a case-local script if present, otherwise use the bundled script.
default_script=compare_degree_spectra.py
if [[ ! -f "$default_script" ]]; then
    default_script="$script_dir/$default_script"
fi
exec env PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    python "${1:-$default_script}"
