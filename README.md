# quicc_dynavis

Plot QuICC dynamo output in Python. Start with [one simulation](examples/demo.ipynb) to inspect energy and dipole time series, compare kinetic and magnetic spectra, and optionally map the radial magnetic field.

## Install

Use Python 3.10 or newer. In a macOS or Linux terminal, run

```bash
git clone --branch main https://github.com/lhyuanmhd/quicc_dynavis.git
cd quicc_dynavis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebooks]'
```

For the plotting library alone, use `python -m pip install -e .`.

## Run one case

Start with a writable copy of your data. Set `case` in the first notebook cell to the **parent of run0**. In the example below it is the directory named `case01`. Use an Ekman directory such as `E1e-5` for the shared diagnostics table.

```text
E1e-5/
└── case01/
    ├── run0/
    │   ├── parameters.cfg
    │   ├── kinetic_energy.dat
    │   ├── magnetic_energy.dat
    │   ├── magnetic_dipolarity.dat
    │   ├── kinetic_l_spectrum0000.dat
    │   ├── kinetic_m_spectrum0000.dat
    │   ├── magnetic_l_spectrum0000.dat
    │   └── magnetic_m_spectrum0000.dat
    └── run1/    (optional continuation)
```

Launch Jupyter from the repository root.

```bash
python -m jupyterlab
```

Open [examples/demo.ipynb](examples/demo.ipynb) and replace the example path in the first code cell with your simulation directory. Then run the cells in order.

```python
case = Path("/path/to/data/E1e-5/case01")
```

Use an absolute path. The notebook creates the figures directory for you.

1. **Time series** — Inspect the energies, dipolarity and dipole angle. Check whether the initial transient has ended. The built-in energy averages skip the first 30% of samples. Check that this cut suits your run.
2. **Spectra** — Compare the kinetic and magnetic tails in degree and order. The example selects the last filenames in sorted order. Check the plotted times, especially for restarts. Temperature spectra are optional.
3. **Outputs** — Find both PNGs in `case01/figures/`. The time-series call also updates `E1e-5/data_E_1.0e-05.csv` for this Ekman number. Rows are matched by q, Ra and Ek. Keep cases with different boundary or initial conditions in separate Ekman directories if they share those values. Preserve a copy before rerunning and avoid concurrent writes to one CSV.

For a repeatable check, run [the time-series and spectra notebook](tests/test_spectra_timeseries_visu.ipynb). It checks the axes and output files. The automatic dynamo and reversal flags use empirical thresholds in [timeseries.py](src/quicc_dynavis/timeseries.py). Review them before comparing surveys.

## Optional field snapshots

Use an extracted NPZ with one-dimensional r, theta and phi arrays and fields indexed by (r, theta, phi). Use increasing radii, angles in radians, and a periodic longitude grid without a duplicate endpoint. If you have a compatible QuICC visualization HDF5 file, run the following from the directory containing `visState0000.hdf5` with the environment active. The [extractor](utils/extract_fields.py) reads mesh, velocity, magnetic and temperature datasets and writes `vis_fields.npz` in that directory.

```bash
python /path/to/quicc_dynavis/utils/extract_fields.py
```

In the field notebooks, edit the first code cell. In the demo, edit the optional final cell. The demo skips this plot if the file is missing.

```python
snapshot = Path("/path/to/vis_fields.npz")
```

| Notebook | Required fields | Result |
| --- | --- | --- |
| [Velocity slices](tests/test_fields_visu.ipynb) | u_r | Equatorial and meridional slices |
| [Field comparison](tests/plot_components.ipynb) | u_r, u_phi, T, B_r | Six panels saved beside the NPZ as `*_components.png` |
| [Demo, final cell](examples/demo.ipynb) | B_r | Radial magnetic field at the outermost sampled radius |

## Troubleshooting

- **Missing run0** — This version reads `run0/parameters.cfg` directly. For a layout such as `runs/run000`, use a separate working directory with the first run copied into `run0` and point `case` at that working directory.
- **Missing Ek folder** — Include a directory named like `E1e-5` in the resolved case path.
- **Import error** — Check the notebook kernel with `import sys; print(sys.executable)` and select the environment used for installation.
