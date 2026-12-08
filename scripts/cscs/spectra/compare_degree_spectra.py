#!/usr/bin/env python3
"""Compare time-averaged velocity and magnetic QuICC degree spectra."""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from quicc_dynavis.io import get_parameters, read_spectra
from quicc_dynavis.plot_style import set_plot_style
from quicc_dynavis.timeseries_utils import discover_run_folders


ROOT = Path(
    "/ritom/scratch/cscs/lyuan/Low_inertia_dynamos/fixed_flux/E1e-5/q_0.5"
)

# Enter one (case directory, start time, stop time) tuple per simulation.
# Use the directory containing runs/. None uses the available endpoint.
# Set a start time for each case if the early evolution should be excluded.
CASES = [
    (ROOT / "Pm_10_Pr_20/Ra2.5e4/stfRa2.5e4Pm5", 0, 10),
    (ROOT / "Pm_5_Pr_10/Ra2.5e4/stfRa1.5e4", 0, 10),
    (ROOT / "Pm_2.5_Pr_5/Ra2.5e4/stf1.5e4", 0, 10),
    (ROOT / "Pm_1_Pr_2/Ra2.5e4/stf1.5e4", 0, 10),
    (ROOT / "Pm_0.5_Pr_1/Ra2.5e4/stfPm1", 0, 10),
]

# Use the transferred CSCS case when available, or override its location.
DEFAULT_INERTIA_FREE_CASE = Path(
    "/ritom/scratch/cscs/lyuan/Inertia_free_dynamo/Fixed_flux/E1e-5/"
    "q_0.5/Ra2.5e4/stfE1e-5q0.5R1.5e4"
)
INERTIA_FREE_CASE = os.environ.get(
    "INERTIA_FREE_CASE",
    str(DEFAULT_INERTIA_FREE_CASE) if DEFAULT_INERTIA_FREE_CASE.is_dir() else "",
)
INERTIA_FREE_WINDOW = (0, 10)

OUTPUT = Path("degree_spectra_velocity_E1e-5_q0.5_Ra2.5e4.pdf")
if INERTIA_FREE_CASE:
    OUTPUT = OUTPUT.with_stem(f"{OUTPUT.stem}_with_IF")


def average_degree_spectrum(runs, field, start, stop):
    """Average snapshots in elapsed time using trapezoidal quadrature."""
    snapshots = {}
    for run in runs:
        for path in sorted(run.glob(f"{field}_l*spectrum*.dat")):
            degree, total, _, _, time = read_spectra(path)
            if not np.isfinite(time):
                raise ValueError(f"Non-finite snapshot time in {path}")
            if (start is not None and time < start) or (stop is not None and time > stop):
                continue
            # Keep the earliest run's snapshot at exact duplicate times.
            snapshots.setdefault(time, (degree, total, path))

    if len(snapshots) < 2:
        raise ValueError(f"{runs[0]}: need at least two {field} degree spectra in the window")

    times = np.array(sorted(snapshots))
    degrees = snapshots[times[0]][0]
    if not degrees.size or not np.all(np.isfinite(degrees)) or np.any(np.diff(degrees) <= 0):
        raise ValueError(f"{runs[0]}: invalid {field} degree grid")

    intervals = np.diff(times)
    weights = np.zeros_like(times)
    weights[:-1] += intervals / 2
    weights[1:] += intervals / 2
    mean = np.zeros_like(degrees)
    for time, weight in zip(times, weights):
        degree, total, path = snapshots[time]
        if not np.array_equal(degrees, degree) or not np.all(np.isfinite(total)):
            raise ValueError(f"Inconsistent degree grid or non-finite energy in {path}")
        mean += weight * total

    return degrees, mean / (times[-1] - times[0]), times


def main():
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, layout="constrained")
    fields = ("kinetic", "magnetic")
    case_info = []
    cases = [(case, start, stop, False) for case, start, stop in CASES]
    if INERTIA_FREE_CASE:
        cases.append((Path(INERTIA_FREE_CASE), *INERTIA_FREE_WINDOW, True))
    for case, start, stop, inertia_free in cases:
        runs = sorted(map(Path, discover_run_folders(case)), key=lambda path: int(path.name[3:]))
        if not runs:
            raise FileNotFoundError(f"No numbered run directories under {case}")
        ek, pm, _, q, ra, _, _ = get_parameters(runs[0] / "parameters.cfg", "no")
        if not np.allclose([ek, q, ra], [1e-5, 0.5, 2.5e4], rtol=1e-6, atol=0):
            raise ValueError(f"{case}: expected E=1e-5, q=0.5, Ra=2.5e4")
        if not inertia_free and (not np.isfinite(pm) or pm <= 0):
            raise ValueError(f"{case}: expected finite positive Pm")
        eta = 0.0 if inertia_free else ek / pm
        case_info.append((eta, pm, case, runs, start, stop))

    if not case_info:
        raise ValueError("Add at least one case to CASES")
    for eta, pm, case, runs, start, stop in sorted(
        case_info, key=lambda info: (info[0] == 0, info[0])
    ):
        print(f"{case}  Pm={pm:g}  E_eta={eta:.3g}")
        if eta == 0:
            label = r"$E_\eta=0$ (IF)"
            style = {"color": "black", "linestyle": "--"}
        else:
            coefficient, exponent = f"{eta:.2e}".split("e")
            label = rf"$E_\eta={float(coefficient):g}\times10^{{{int(exponent)}}}$"
            style = {}
        for ax, field in zip(axes, fields):
            degree, mean, times = average_degree_spectrum(runs, field, start, stop)
            positive = (degree > 0) & (mean > 0)
            if not positive.any():
                raise ValueError(f"{case}: no positive {field} levels at l > 0")
            ax.loglog(degree[positive], mean[positive], label=label, **style)
            print(f"  {field}: {times.size:,} spectra, t={times[0]:g} to {times[-1]:g}")

    for ax, title in zip(axes, ("(a) Velocity", "(b) Magnetic field")):
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"$\ell$")
        ax.set_ylabel("Spectrum")
    axes[1].legend(
        loc="lower left", frameon=False, fontsize=9,
        labelspacing=0.35, handlelength=2.2,
    )
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
