#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} != --inside-uenv ]]; then
    exec uenv run --view=default prgenv-gnu/26.3:v1 -- \
        bash "${BASH_SOURCE[0]}" --inside-uenv "$@"
fi
shift

repo=${REPO:-/ritom/scratch/cscs/lyuan/quicc_dynavis}
root=${1:-/ritom/scratch/cscs/lyuan/Low_inertia_dynamos/fixed_flux/E1e-5/q_0.5}
source "$HOME/.venvs/plotenv/bin/activate"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
plotter="$repo/scripts/cscs/snapshots/plot_inertia_sweep.py"

cd "$root"
mkdir -p figures
bundle=figures/Ra2.5e4_inertia_slices.npz
tmp=$(mktemp figures/.inertia_slices.XXXXXX)
trap 'rm -f -- "$tmp"' EXIT

python "$plotter" collect \
    Pm_10_Pr_20/Ra2.5e4/stfRa2.5e4Pm5/runs/run001/visu_0105/vis_fields_0000.npz \
    Pm_5_Pr_10/Ra2.5e4/stfRa1.5e4/runs/run001/visu_0080/vis_fields_0000.npz \
    Pm_2.5_Pr_5/Ra2.5e4/stf1.5e4/runs/run001/visu_0080/vis_fields_0000.npz \
    Pm_1_Pr_2/Ra2.5e4/stf1.5e4/runs/run000/visu_0080/vis_fields_0000.npz \
    Pm_0.5_Pr_1/Ra2.5e4/stfPm1/runs/run000/visu_0069/vis_fields_0000.npz \
    > "$tmp"
mv -- "$tmp" "$bundle"

output=figures/E1e-5_Ra2.5e4_q0.5_inertia_sweep.pdf
python "$plotter" plot "$bundle" "$output"
printf 'Saved %s/%s\n' "$PWD" "$output"
