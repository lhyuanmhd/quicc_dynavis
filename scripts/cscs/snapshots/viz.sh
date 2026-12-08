#!/usr/bin/env bash
set -euo pipefail

# Run from the simulation case directory inside the plotting uenv.
# Usage: REPO=/path/to/quicc_dynavis bash viz.sh --snapshots --missing
export REPO=${REPO:-/ritom/scratch/cscs/lyuan/quicc_dynavis}
export MPLBACKEND=${MPLBACKEND:-Agg}
scratch=$(mktemp -d)
export scratch
trap 'rm -rf -- "$scratch"' EXIT

mkdir -p "$scratch/scripts/lumi/visu_forces"
cp -R "$REPO/src/quicc_dynavis" "$scratch/"
export PYTHONPATH="$scratch:$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

python - <<'PY'
import os
from pathlib import Path

repo = Path(os.environ["REPO"])
scratch = Path(os.environ["scratch"])

# The stable16 radial grid can be descending. Use its actual outermost point
# for the CMB default and accept explicitly requested radii in either order.
fields = scratch / "quicc_dynavis/fields_snapshot.py"
code = fields.read_text()
start = code.index("    if at_r >= r[0]", code.index("def plot_cmb("))
end = code.index('    if field_name == "div uh":', start)
code = code[:start] + """    if at_r == 1.0:
        r_id = np.argmax(r)
    elif r.min() <= at_r <= r.max():
        r_id = np.argmin(np.abs(r - at_r))
    else:
        raise ValueError(f"Requested radius {at_r} is outside the grid")

""" + code[end:]
fields.write_text(code)

source = repo / "scripts/lumi/visu_snapshots.py"
code = source.read_text()
start = code.index(
    '    fields_snapshot.plot_equatorial(\n        str(case_dir), data, "w_z",',
    code.index("def plot_snapshot_panel("),
)
end = code.index("    fields_snapshot.plot_equatorial(", start + 5)
block = code[start:end].rstrip()
direct = block.replace('"w_z"', '"curl_u_axial"')
code = (
    code[:start]
    + '    if {"w_r", "w_theta"}.issubset(data.files):\n'
    + "\n".join("    " + line for line in block.splitlines())
    + '\n    elif "curl_u_axial" in data.files:\n'
    + "\n".join("    " + line for line in direct.splitlines())
    + '''
    else:
        ax02.axis("off")
        ax02.text(0.5, 0.5, "Axial vorticity unavailable",
                  ha="center", va="center", transform=ax02.transAxes)

'''
    + code[end:]
)
start = code.index("            helicity_suffixes = (")
end = code.index("            magnetic_out = ", start)
block = code[start:end].rstrip()
code = (
    code[:start]
    + '            if {"w_r", "w_theta", "w_phi"}.issubset(data.files):\n'
    + "\n".join("    " + line if line.strip() else "" for line in block.splitlines())
    + '\n            else:\n                print("[SKIP] Helicity requires velocity curl components")\n\n'
    + code[end:]
)
dest = scratch / "scripts/lumi/visu_snapshots.py"
compile(code, str(dest), "exec")
dest.write_text(code)
PY

# The upstream driver expects its companion scripts one level up.
for script in visu_timeseries.py visu_spectra.py; do
    ln -s "$REPO/scripts/lumi/$script" "$scratch/scripts/lumi/$script"
done
ln -s "$REPO/scripts/lumi/visu_forces/visu_udotgradu_coriolis.py" \
    "$scratch/scripts/lumi/visu_udotgradu_coriolis.py"
sed 's/_snapshots\.png/_snapshots.pdf/' "$REPO/scripts/lumi/visu_forces/viz.sh" \
    > "$scratch/scripts/lumi/visu_forces/viz.sh"
bash "$scratch/scripts/lumi/visu_forces/viz.sh" "$@"
