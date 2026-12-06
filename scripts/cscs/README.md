# CSCS plotting workflows

Activate your plotting environment and point `REPO` at your QuICC Dynavis
checkout. The commands below work from a Daint shell.

```bash
source ~/.venvs/plotenv/bin/activate
REPO=/capstor/scratch/cscs/lyuan/quicc_dynavis
```

## Compare time-averaged degree spectra

Edit `CASES` in [compare_degree_spectra.py](compare_degree_spectra.py). Each
entry specifies a case directory containing `runs/` and a start and stop
time. Use `None` for an available endpoint. Set the start time from the
time series if the comparison should cover only the saturated state.

```bash
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" \
    python "$REPO/scripts/cscs/compare_degree_spectra.py"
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
bash "$REPO/scripts/cscs/plot_phase_space.sh" "Intermittent"
```

The script drops the first 1% of aligned samples, recalculates elapsed-time
weights, and plots the unsmoothed density in $(RoE^{-1/3}, f_{\mathrm{dip}})$
with horizontal display limits of 0.1–0.5. The PDF is saved in
`phase_space/` under the case directory and its name includes `E`, `Pm`,
`Pr`, and `Ra`.
