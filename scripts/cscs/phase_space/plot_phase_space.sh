#!/usr/bin/env bash
set -euo pipefail

# Default to the current case directory and accept an optional title.
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
CASE="${CASE:-$PWD}"
LABEL="${1:-Dipolar}"
export MPLBACKEND=Agg

env PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" python - "$CASE" "$LABEL" <<'PY'
import sys
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt

from quicc_dynavis.io import get_parameters
from quicc_dynavis.timeseries_diagnostics import load_phase_space
from quicc_dynavis.timeseries_plotting import plot_phase_space
from quicc_dynavis.timeseries_utils import discover_run_folders

case = Path(sys.argv[1]).resolve()
labels = [sys.argv[2]]

# Discard the first 1% of aligned samples and recompute the time weights.
full_data = load_phase_space(case)
n_total = full_data.time.size
n_drop = ceil(0.01 * n_total)
if n_total - n_drop < 2:
    raise SystemExit("At least two aligned samples must remain after trimming.")
t_start = float(full_data.time[n_drop])
t_end = float(full_data.time[-1])
del full_data

data = load_phase_space(case, time_window=(t_start, t_end))
print(f"Removed {n_drop:,} of {n_total:,} aligned samples")
print(f"Retained {data.time.size:,} samples from t={t_start:.6g} to {t_end:.6g}")

# Use the simulation parameters from the first numbered run in the filename.
first_run = min(
    map(Path, discover_run_folders(case)),
    key=lambda path: int(path.name[3:]),
)
E, Pm, Pr, _, Ra, _, _ = get_parameters(first_run / "parameters.cfg", "no")
tag = f"E{E:g}_Pm{Pm:g}_Pr{Pr:g}_Ra{Ra:g}"

# Set display limits without clipping the data used for the density.
fig, axes = plot_phase_space(data, labels=labels, bins=100)
axes[0].set_xlim(0.10, 0.50)
output_dir = case / "phase_space"
output_dir.mkdir(exist_ok=True)
output = output_dir / f"phase_space_density_{tag}_trim01.pdf"
fig.savefig(output, bbox_inches="tight")
plt.close(fig)
print(f"Saved {output}")
PY
