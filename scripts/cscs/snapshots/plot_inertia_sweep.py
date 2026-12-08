"""Collect QuICC snapshot slices on Daint and render a shared-scale comparison."""

import argparse
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

from quicc_dynavis.io import get_parameters


def cell_edges(grid, lower, upper):
    return np.r_[lower, (grid[:-1] + grid[1:]) / 2, upper]


def collect_snapshot(path):
    """Use spherical cell volumes on the sampled grid for snapshot RMS values."""
    cfg = path.parent.parent / "parameters.cfg"
    ek, pm, pr, _, ra, _, _ = get_parameters(cfg, "no")
    if min(ek, pm, pr, ra) <= 0:
        raise ValueError(f"Expected positive E, Pm, Pr and Ra in {cfg}")
    with np.load(path) as data:
        r_order = np.argsort(data["r"])
        t_order = np.argsort(data["theta"])
        r = data["r"][r_order]
        theta = data["theta"][t_order]
        phi = data["phi"]
        if not np.allclose(np.diff(np.r_[phi, phi[0] + 2 * np.pi]), 2 * np.pi / phi.size):
            raise ValueError(f"Expected a uniform periodic longitude grid in {path}")
        radial_edges = cell_edges(r, 0, r[-1])
        theta_edges = cell_edges(theta, 0, np.pi)
        radial_weights = np.diff(radial_edges**3) / 3
        theta_weights = -np.diff(np.cos(theta_edges))
        weights = radial_weights[:, None] * theta_weights[None, :]
        ur = data["u_r"][r_order][:, t_order]
        ut = data["u_theta"][r_order][:, t_order]
        up = data["u_phi"][r_order][:, t_order]
        advection = data["u_dot_grad_u_magnitude"][r_order][:, t_order] * (ek / pm)
        horizontal = ur * np.sin(theta)[None, :, None] + ut * np.cos(theta)[None, :, None]
        advection_sq = np.sum(weights * np.mean(advection**2, axis=2))
        coriolis_sq = np.sum(weights * np.mean(horizontal**2 + up**2, axis=2))
        if not np.isfinite(advection_sq) or not np.isfinite(coriolis_sq) or coriolis_sq <= 0:
            raise ValueError(f"Could not compute finite force RMS values for {path}")
        left = np.searchsorted(theta, np.pi / 2) - 1
        fraction = (np.pi / 2 - theta[left]) / (theta[left + 1] - theta[left])
        ur_slice = (1 - fraction) * ur[:, left] + fraction * ur[:, left + 1]
        advection_slice = (1 - fraction) * advection[:, left] + fraction * advection[:, left + 1]
        br = data["B_r"][r_order[-1], t_order, :]
        br_rms = np.sqrt(np.dot(theta_weights, np.mean(br**2, axis=1)) / 2)
        return dict(
            r=r, theta=theta, phi=phi, ur=ur_slice, advection=advection_slice,
            br=br, br_rms=br_rms, ratio=np.sqrt(advection_sq / coriolis_sq),
            pm=pm, pr=pr, ek=ek, ra=ra, time=float(data["time"]),
        )


def render(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, PowerNorm
    from matplotlib.patches import Circle, PathPatch

    cases.sort(key=lambda case: case["ratio"])
    fig = plt.figure(figsize=(3.0 * len(cases) + 0.75, 8.7), layout="constrained")
    grid = fig.add_gridspec(
        3, len(cases) + 1, width_ratios=[1] * len(cases) + [0.045],
        height_ratios=[0.62, 1, 1],
    )
    for row, (key, label, cmap) in enumerate((
        ("br", r"$B_r$", "PuOr"),
        ("ur", r"$u_r$", "RdBu_r"),
        ("advection", r"$E_\eta |(\mathbf{u}\cdot\nabla)\mathbf{u}|$", "magma"),
    )):
        vmax = np.quantile(np.concatenate([np.abs(case[key]).ravel() for case in cases]), .99)
        # Keep one scale per row while preserving detail at low inertia.
        norm = PowerNorm(0.5, 0, vmax) if row == 2 else Normalize(-vmax, vmax)
        for col, case in enumerate(cases):
            ax = fig.add_subplot(grid[row, col], projection="mollweide" if row == 0 else None)
            phi = case["phi"]
            phi_edges = np.r_[phi - np.pi / len(phi), phi[-1] + np.pi / len(phi)]
            if row == 0:
                theta_edges = cell_edges(case["theta"], 0, np.pi)
                # Center the periodic seam on the Mollweide boundary.
                lon_edges = np.linspace(-np.pi, np.pi, len(phi) + 1)
                image = ax.pcolormesh(lon_edges, np.pi / 2 - theta_edges, case[key], cmap=cmap, norm=norm, rasterized=True)
                outline = PathPatch(
                    ax.patch.get_path(), transform=ax.patch.get_transform(),
                    fill=False, edgecolor="black", linewidth=0.7, clip_on=False,
                )
                coefficient, exponent = f"{case['ek'] / case['pm']:.2e}".split("e")
                ekman_label = rf"{float(coefficient):g}\times10^{{{int(exponent)}}}"
                ax.set_title(
                    rf"$E_\eta={ekman_label}$" + "\n"
                    + rf"$I/C={case['ratio']:.2g}$, $B_{{r,\mathrm{{rms}}}}={case['br_rms']:.2g}$",
                    fontsize=11, pad=10,
                )
            else:
                radii = cell_edges(case["r"], 0, case["r"][-1])
                x = radii[:, None] * np.cos(phi_edges)
                y = radii[:, None] * np.sin(phi_edges)
                image = ax.pcolormesh(x, y, case[key], cmap=cmap, norm=norm, rasterized=True)
                ax.set_aspect("equal")
                outline = Circle(
                    (0, 0), radii[-1], fill=False, edgecolor="black",
                    linewidth=0.7, clip_on=False,
                )
            ax.add_patch(outline)
            ax.set_axis_off()
            if col == 0:
                ax.text(-.045, .5, label, transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=11)
        fig.colorbar(image, cax=fig.add_subplot(grid[row, -1]), extend="max" if row == 2 else "both")
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("snapshots", nargs="+", type=Path)
    plot = sub.add_parser("plot")
    plot.add_argument("bundle", type=Path)
    plot.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        bundle = {}
        for index, path in enumerate(args.snapshots):
            for key, value in collect_snapshot(path).items():
                bundle[f"{index}_{key}"] = value
        buffer = BytesIO()
        np.savez_compressed(buffer, **bundle)
        sys.stdout.buffer.write(buffer.getbuffer())
    else:
        with np.load(args.bundle) as bundle:
            groups = {}
            for entry in bundle.files:
                index, key = entry.split("_", 1)
                array = bundle[entry]
                groups.setdefault(index, {})[key] = array.item() if array.ndim == 0 else array
        render(list(groups.values()), args.output)


if __name__ == "__main__":
    main()
