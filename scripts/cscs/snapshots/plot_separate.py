"""Plot radial velocity, boundary magnetic field and advective acceleration."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quicc_dynavis import fields_snapshot
from quicc_dynavis.io import get_parameters


def plot_separate(
    npz: Path, output_dir: Path, parameters: Path | None = None,
    *, br_percentile: float = 95.0,
):
    """Write one PDF per field for the selected visualization snapshot."""
    if not 0 < br_percentile <= 100:
        raise ValueError("br_percentile must be in (0, 100].")
    run_dir = npz.parent.parent
    if parameters is None:
        parameters = run_dir / "parameters.cfg"
        if not parameters.is_file():
            parameters = npz.parent / "parameters.cfg"
    ek, pm, pr, _, ra, _, _ = get_parameters(parameters, "no")
    values = {"E": ek, "Ra": ra, "Pm": pm, "Pr": pr}
    missing = [key for key, value in values.items() if not np.isfinite(value) or value == 0]
    if missing:
        raise ValueError(f"Missing or invalid {', '.join(missing)} in {parameters}")
    label = "_".join(f"{key}{value:.15g}" for key, value in values.items())
    prefix = f"{label}_{run_dir.name}_{npz.parent.name}"

    with np.load(npz) as data:
        inertia = "u_dot_grad_u_magnitude"
        if inertia not in data:
            raise ValueError("NPZ lacks advection. Rerun postprocess_visu.sh --force.")

        # The CMB plotter expects ascending radius. Reorder only the CMB input.
        order = np.argsort(data["r"])
        cmb = {
            "r": data["r"][order],
            "theta": data["theta"],
            "phi": data["phi"],
            "B_r": data["B_r"][order],
        }
        output_dir.mkdir(parents=True, exist_ok=True)

        for field, suffix in (("u_r", "ur_equatorial"), (inertia, "udotgradu_equatorial")):
            fig, ax = plt.subplots(figsize=(6, 6))
            limits = {}
            if field == inertia:
                # Use the same interpolation as the equatorial plot for its scale.
                theta = data["theta"]
                index = np.argsort(theta)
                upper = np.searchsorted(theta[index], np.pi / 2)
                left, right = index[upper - 1:upper + 1]
                weight = (np.pi / 2 - theta[left]) / (theta[right] - theta[left])
                values = data[inertia]
                equator = (1 - weight) * values[:, left, :] + weight * values[:, right, :]
                limits = {"vmin": 0, "vmax": float(np.nanpercentile(equator, 98)) or 1}
            fields_snapshot.plot_equatorial(str(npz.parent), data, field, ax=ax, **limits)
            output = output_dir / f"{prefix}_{suffix}.pdf"
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(output)

        shell = cmb["B_r"][-1]
        magnitudes = np.abs(shell[np.isfinite(shell)])
        if not magnitudes.size:
            raise ValueError("The outermost B_r shell has no finite values.")
        br_limit = np.percentile(magnitudes, br_percentile) or magnitudes.max() or 1.0

        fig = plt.figure(figsize=(8, 4.5))
        ax = fig.add_subplot(projection="mollweide")
        fields_snapshot.plot_cmb(
            str(npz.parent), cmb, "B_r", ax=ax, at_r=cmb["r"][-1],
            vmin=-br_limit, vmax=br_limit,
        )
        output = output_dir / f"{prefix}_Br_CMB.pdf"
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Path to vis_fields_0000.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--parameters", type=Path, help="Override the run parameters.cfg")
    parser.add_argument(
        "--br-percentile", type=float, default=95.0,
        help="Percentile of absolute CMB B_r for the symmetric color limits (default: 95)",
    )
    args = parser.parse_args()
    if not 0 < args.br_percentile <= 100:
        parser.error("--br-percentile must be in (0, 100].")
    plot_separate(args.npz.resolve(), args.out_dir, args.parameters, br_percentile=args.br_percentile)
