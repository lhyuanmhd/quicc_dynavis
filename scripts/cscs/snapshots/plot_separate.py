"""Plot radial velocity, boundary magnetic field and advective acceleration."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quicc_dynavis import fields_snapshot


def plot_separate(npz: Path, output_dir: Path):
    """Write one PDF per field for the selected visualization snapshot."""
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
        prefix = f"{npz.parent.parent.name}_{npz.parent.name}"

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

        fig = plt.figure(figsize=(8, 4.5))
        ax = fig.add_subplot(projection="mollweide")
        fields_snapshot.plot_cmb(
            str(npz.parent), cmb, "B_r", ax=ax, at_r=cmb["r"][-1]
        )
        output = output_dir / f"{prefix}_Br_CMB.pdf"
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Path to vis_fields_0000.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plot_separate(args.npz.resolve(), args.out_dir)
