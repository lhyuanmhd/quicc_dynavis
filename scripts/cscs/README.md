# CSCS plotting workflows

Activate your plotting environment and point `REPO` at your QuICC Dynavis
checkout. The commands below work from a Daint shell.

```bash
source ~/.venvs/plotenv/bin/activate
export REPO=/ritom/scratch/cscs/lyuan/quicc_dynavis
```

## Compare time-averaged degree spectra

Edit `CASES` in [compare_degree_spectra.py](spectra/compare_degree_spectra.py). Each
entry specifies a case directory containing `runs/` and a start and stop
time. Use `None` for an available endpoint. Set the start time from the
time series if the comparison should cover only the saturated state.

```bash
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    python "$REPO/scripts/cscs/spectra/compare_degree_spectra.py"
```

The default comparison checks $E=10^{-5}$, $q=0.5$, and $Ra=2.5\times10^4$.
It reads kinetic and magnetic degree snapshots under the numbered run
directories, weights them by elapsed time, and plots one pair of curves per
case. The velocity panel uses the raw QuICC kinetic spectrum without an
`E_eta` multiplier. The magnetic panel uses the same averaging and raw
energy scale as before. Set `INERTIA_FREE_CASE` to the transferred case
directory to overlay its spectra as black dashed curves. Include
`parameters.cfg` in the first numbered run and set `INERTIA_FREE_WINDOW`
in the script if needed. The PDF is saved to `OUTPUT`, relative to the
working directory.

## Plot instantaneous dipolarity against inertia

Run from the case directory containing `runs/`, or set `CASE` explicitly.
Pass the panel title as the first argument. The default title is `Dipolar`.

```bash
cd /path/to/case
bash "$REPO/scripts/cscs/phase_space/plot_phase_space.sh" "Intermittent"
```

The script drops the first 1% of aligned samples, recalculates elapsed-time
weights, and plots the unsmoothed density in $(RoE^{-1/3}, f_{\mathrm{dip}})$
with horizontal display limits of 0.1–0.5. The PDF is saved in
`phase_space/` under the case directory and its name includes `E`, `Pm`,
`Pr`, and `Ra`.

## Extract and plot visualization snapshots

On Daint, activate the plotting environment and run from the case directory
containing `runs/`.

```bash
uenv run --view=default prgenv-gnu/26.3:v1 -- bash
source ~/.venvs/plotenv/bin/activate
export REPO=/ritom/scratch/cscs/lyuan/quicc_dynavis
cd /path/to/case
bash "$REPO/scripts/cscs/snapshots/postprocess_visu.sh" runs/run001/visu_0105
bash "$REPO/scripts/cscs/snapshots/viz.sh" --snapshots --missing
```

The extractor writes `vis_fields_0000.npz` next to `visState0000.hdf5`.
The plotter saves PDFs in the case's `figures/` directory. To select a
single snapshot, add `--run 001 --visu 0105` to the plotting command.

### Separate equatorial and CMB plots

From the case directory, use `--force` once to refresh an older NPZ with
the grid-based, unscaled magnitude of the advective acceleration.

```bash
visu=runs/run001/visu_0105
bash "$REPO/scripts/cscs/snapshots/postprocess_visu.sh" --force "$visu"
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    python "$REPO/scripts/cscs/snapshots/plot_separate.py" "$visu/vis_fields_0000.npz"
```

This writes one PDF each for equatorial radial velocity, CMB radial magnetic
field, and equatorial advective acceleration magnitude. Each filename
includes E, Ra, Pm, and Pr from the run’s `parameters.cfg`, followed by
the run and visualization identifiers. Use `--parameters` to select a
different configuration file.

The CMB color limits are symmetric about zero and default to the 95th
percentile of absolute radial field. Use `--br-percentile 90` for more
contrast or `--br-percentile 100` to show the full range.

### Compare snapshots across an inertia sweep

Use [plot_inertia_sweep.py](snapshots/plot_inertia_sweep.py) to plot CMB radial
magnetic field, equatorial radial velocity, and equatorial advection scaled
by the magnetic Ekman number. Columns are sorted by the ratio of
volume-weighted RMS inertia to RMS Coriolis. Each row shares a color scale.

With the plotting environment active, collect the slices from the snapshot
NPZs. Each NPZ should contain `u_dot_grad_u_magnitude`, and its parent run
should contain `parameters.cfg`.

```bash
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
python "$REPO/scripts/cscs/snapshots/plot_inertia_sweep.py" collect \
    /path/to/first/vis_fields_0000.npz /path/to/second/vis_fields_0000.npz \
    > snapshot_slices.npz
python "$REPO/scripts/cscs/snapshots/plot_inertia_sweep.py" plot \
    snapshot_slices.npz inertia_sweep.png
```

You can transfer the small `snapshot_slices.npz` bundle and run the plotting
step locally.
