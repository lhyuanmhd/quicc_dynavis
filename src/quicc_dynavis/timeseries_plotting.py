"""Plotting helpers for QuICC dynamo time series."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .timeseries_data import TimeseriesData, HydroTimeseriesData 
from .timeseries_diagnostics import DynamoDiagnostics, HydroDiagnostics


import matplotlib.pyplot as plt

# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
#     "mathtext.fontset": "stix",

#     "font.size": 14,
#     "axes.labelsize": 14,
#     "axes.titlesize": 14,
#     "xtick.labelsize": 14,
#     "ytick.labelsize": 14,
#     "legend.fontsize": 14,
# })

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "font.size": 18,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 15,
})

fig, axes_array = plt.subplots(
    3, 1,
    figsize=(12.2, 6.2),
    sharex=True,
    dpi=180,
    squeeze=False,
)



DEFAULT_COLORS = {
    "kinetic": "royalblue",
    "magnetic": "darkorange",
    "dipolarity": "red",
    "dipole_angle": "k",#"gray",
    "nusselt": "purple",
    "temperature": "brown",
    "viscous": "teal",
    "ohmic": "peru",
    "fohm": "dimgray",
    "ED_orientation": "darkgreen",
}

def resolve_time_limits(
    time: np.ndarray,
    xlim=None,
    padding_fraction: float = 0.05,
) -> tuple[float, float]:
    """Return explicit time-axis limits.

    When xlim is supplied, it must contain exactly two values. Otherwise,
    limits are inferred from the supplied time array with a small padding.
    """
    if xlim is not None:
        if len(xlim) != 2:
            raise ValueError(
                "xlim must contain exactly two values: (xmin, xmax)"
            )
        return float(xlim[0]), float(xlim[1])

    if len(time) == 0:
        raise ValueError("Cannot infer x-axis limits from an empty time array")

    time_min = float(np.nanmin(time))
    time_max = float(np.nanmax(time))
    time_span = time_max - time_min

    if time_span == 0:
        padding = max(abs(time_min) * padding_fraction, 1.0)
    else:
        padding = padding_fraction * time_span

    return time_min - padding, time_max + padding


def create_timeseries_figure(
    has_dissipation: bool,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Create the standard dynamo time-series figure."""
    plt.close("all")

    panel_count = 5 if has_dissipation else 4
    figure_height = 12 if has_dissipation else 10

    fig, axes_array = plt.subplots(
        panel_count,
        1,
        figsize=(8, figure_height),
        sharex=True,
        dpi=180,
        squeeze=False,
    )

    axes = tuple(axes_array[:, 0])
    return fig, axes


def create_dipolarity_figure():
    """Create the three-panel energy/dipole plot for reversal analysis.

    Panels: kinetic + magnetic energy, dipole components, and
    dipolarity + dipole tilt (dual y axes).
    """
    plt.close("all")

    # fig, axes_array = plt.subplots(
    #     3,
    #     1,
    #     figsize=(10, 8.1),
    #     sharex=True,
    #     dpi=180,
    #     squeeze=False,
    #     gridspec_kw={"height_ratios": [1.05, 1.0, 1.15]},
    # )
    # fig.subplots_adjust(
    #     left=0.11, right=0.88, bottom=0.09, top=0.93, hspace=0.075
    # )

    fig, axes_array = plt.subplots(
        3, 1,
        figsize=(12.2, 6.2),
        sharex=True,
        dpi=180,
        squeeze=False,
    )

    fig.subplots_adjust(
        left=0.11,
        right=0.89,    # 留出 theta 右侧 y-axis
        top=0.92,
        bottom=0.11,
        hspace=0.12,
    )
    return fig, tuple(axes_array[:, 0])


def create_dipolarity_figure_four_panel():
    """Retain the original four-panel layout for optional reuse."""
    plt.close("all")
    fig, axes_array = plt.subplots(
        4, 1, figsize=(10, 9), sharex=True, dpi=180, squeeze=False,
    )
    return fig, tuple(axes_array[:, 0])

def create_equatorial_dipole_figure():
    """Create the equatorial-dipole evolution figure."""

    fig, axes = plt.subplots(
        1,
        1,
        figsize=(12, 5),
        sharex=True,
    )

    fig.subplots_adjust(
        hspace=0.08,
    )

    return fig, axes

def create_hydro_timeseries_figure(
    has_dissipation: bool,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Create the standard hydro time-series figure."""
    plt.close("all")

    panel_count = 3 if has_dissipation else 2
    figure_height = 8 if has_dissipation else 6

    fig, axes_array = plt.subplots(
        panel_count,
        1,
        figsize=(8, figure_height),
        sharex=True,
        dpi=180,
        squeeze=False,
    )

    return fig, tuple(axes_array[:, 0])


def plot_kinetic_energy_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Plot physical kinetic energy."""
    ax.plot(
        data.tkin,
        diagnostics.physical_kinetic_energy,
        color=DEFAULT_COLORS["kinetic"],
        label=r"$\mathcal{E}_{kin}$",
    )

    ax.set_title(
        rf"$E: {data.Ek:.1e}, Ra: {data.Ra:.2e}, "
        rf"q: {data.q:.2f}, "
        rf"(N,L,M): ({data.N},{data.L},{data.M})$"
    )
    ax.set_ylabel("Energy density")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.legend()

def plot_magnetic_energy_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Plot magnetic energy only."""
    ax.plot(
        data.tmag,
        data.mag_total,
        color=DEFAULT_COLORS["magnetic"],
        label=r"$\mathcal{E}_{mag}$", #fixed y label 
    )

    ax.set_title(
        rf"$E: {data.Ek:.1e}, Ra: {data.Ra:.2e}, "
        rf"q: {data.q:.2f}, "
        rf"(N,L,M): ({data.N},{data.L},{data.M})$"
    )
    ax.set_ylabel(r"$\mathcal{E}_{mag}$") 
    ax.set_yscale("log")
    ax.set_xlim(time_limits)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.legend()


from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter


def set_sparse_log_ticks(ax, max_ticks=4):
    """Automatically select sparse, readable ticks on a log y-axis."""
    ymin, ymax = ax.get_ylim()

    if ymin <= 0 or ymax <= ymin:
        return

    exponents = range(
        int(np.floor(np.log10(ymin))),
        int(np.ceil(np.log10(ymax))) + 1,
    )

    candidates = sorted(
        m * 10.0**n
        for n in exponents
        for m in (1, 2, 5)
        if ymin <= m * 10.0**n <= ymax
    )

    if len(candidates) > max_ticks:
        indices = np.linspace(
            0, len(candidates) - 1, max_ticks
        ).round().astype(int)
        candidates = [candidates[i] for i in indices]

    ax.yaxis.set_major_locator(FixedLocator(candidates))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{x:.3g}")
    )
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_magnetic_kinetic_energy_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Plot magnetic and physical kinetic energies on one logarithmic axis.

    Use the same kinetic-energy diagnostic as the existing kinetic panel,
    rather than re-scaling the stored kinetic energy a second time.
    """
    ax.plot(
        data.tmag,
        data.mag_total,
        color=DEFAULT_COLORS["magnetic"],
        lw=1.25,
        label=r"$\mathcal{E}_{\rm mag}$",
    )
    ax.plot(
        data.tkin,
        diagnostics.physical_kinetic_energy,
        color=DEFAULT_COLORS["kinetic"],
        lw=1.20,
        label=r"$\mathcal{E}_{\rm kin}$",
    )
    # Keep E_eta in the stand-alone figure title; the shared parameters
    # can instead be moved into the caption of a multi-case publication plot.
    pm = getattr(data, "Pm", None)
    if pm is not None and float(pm) > 0:
        e_eta = data.Ek / float(pm)
        title = (
            rf"$E={data.Ek:.1e},\quad Ra={data.Ra:.1e},\quad "
            rf"q={data.q:.2f},\quad E_\eta={e_eta:.2e}$"
        )
    else:
        title = (
            rf"$E={data.Ek:.1e},\quad Ra={data.Ra:.1e},\quad "
            rf"q={data.q:.2f}$"
        )
    ax.set_title(title, fontsize=13, pad=8)
    #ax.set_ylabel("Energy density")
    ax.set_ylabel(r"$\mathcal{E}$", fontsize=16)
    ax.set_yscale("log")
    ax.set_xlim(time_limits)
    if ylim is not None:
        ax.set_ylim(ylim)

    set_sparse_log_ticks(ax, max_ticks=4)
    #ax.legend(loc="upper right", ncol=2, frameon=False)
    ax.legend(loc="upper right",ncol=2,frameon=True,facecolor="white",edgecolor="none",framealpha=0.65)



def plot_magnetic_thermal_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Plot magnetic energy and scaled thermal perturbation energy."""
    ax.plot(
        data.ttem,
        data.Ek * diagnostics.thermal_perturbation,
        color=DEFAULT_COLORS["temperature"],
        label=r"$E \mathcal{E}_{t}$",
    )

    ax.plot(
        data.tmag,
        data.mag_total,
        color=DEFAULT_COLORS["magnetic"],
        label=r"$\mathcal{E}_{mag}$",
    )

    ax.set_ylabel("Energy density")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.legend()


def plot_dipolarity_panel(
    ax: Axes,
    data: TimeseriesData,
    time_limits: tuple[float, float],
    ylabel: str = "Dipolarity",
) -> None:
    """Plot dipolarity."""
    if len(data.tdip) > 0 and len(data.fdip) > 0:
        ax.plot(
            data.tdip,
            data.fdip,
            color=DEFAULT_COLORS["dipolarity"],
            label=r"$f_{\mathrm{dip}}$",
            alpha=0.6,
        )

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_xlim(time_limits)


def plot_dipole_angle_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    *,
    set_xlabel: bool,
    ylabel: str = "Dipole angle (deg)",
) -> None:
    """Plot dipole tilt angle."""
    if len(data.tdip) > 0 and len(diagnostics.dipole_angle) > 0:
        ax.plot(
            data.tdip,
            diagnostics.dipole_angle,
            color=DEFAULT_COLORS["dipole_angle"],
            alpha=0.7,
        )

    ax.axhline(
        90,
        linestyle="--",
        alpha=0.4,
        label=r"$90^{\circ}$",
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(-5, 185)
    ax.set_yticks([0, 90, 180])
    ax.set_xlim(time_limits)

    if set_xlabel:
        ax.set_xlabel("Time")

    ax.legend()

def plot_dipolarity_tilt_panel(
    ax: Axes,
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    *,
    set_xlabel: bool = True,
) -> Axes:
    """Overlay dipolarity (left) and tilt in degrees (right).

    The fixed 0--1 and 0--180 scales prevent the twin axes from changing
    their visual correspondence between simulation cases.
    """
    lines = []
    if len(data.tdip) and len(data.fdip):
        line, = ax.plot(
            data.tdip,
            data.fdip,
            color=DEFAULT_COLORS["dipolarity"],
            alpha=0.65,
            lw=1.15,
            label=r"$f_{\mathrm{dip}}$",
            zorder=2,
        )
        lines.append(line)
    ax.set_ylabel(r"$f_{\mathrm{dip}}$")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(time_limits)

    ax_tilt = ax.twinx()
    if len(data.tdip) and len(diagnostics.dipole_angle):
        tilt, = ax_tilt.plot(
            data.tdip,
            diagnostics.dipole_angle,
            color=DEFAULT_COLORS["dipole_angle"],  # medium gray
            alpha=0.8,
            lw=1.45,
            label=r"$\theta$",
            zorder=3,
        )
        lines.append(tilt)
    ax_tilt.axhline(90, color="0.4", lw=0.9, ls="--", alpha=0.5, zorder=0)
    ax_tilt.set_ylabel(r"$\theta$ (deg)")
    ax_tilt.set_ylim(0, 180)
    ax_tilt.set_yticks([0, 90, 180])
    ax_tilt.set_xlim(time_limits)
    ax_tilt.grid(False)

    if set_xlabel:
        ax.set_xlabel("Time")
    if lines:
        ax.legend(
            handles=lines, loc="upper left", ncol=2,
            bbox_to_anchor=(0.01, 0.99),
            frameon=False, columnspacing=1.2,
            handlelength=1.7, borderaxespad=0.2,
        )
    return ax_tilt


def plot_dipole_components_panel(
    ax: Axes,
    data: TimeseriesData,
    time_limits: tuple[float, float],
    *,
    set_xlabel: bool,
    ylabel: str = "Dipole",
) -> None:
    """Plot axial and equatorial dipole Gauss coefficients."""

    if (
        len(data.tdip) > 0
        and len(data.g10) > 0
        and len(data.g11) > 0
        and len(data.h11) > 0
    ):
        ed_amp = np.sqrt(data.g11**2 + data.h11**2)

        ax.semilogy(
            data.tdip,
            np.abs(data.g10),
            color="#236A9F",
            linewidth=1.3,
            alpha=0.9,
            label=r"$|g_1^0|$",
        )

        ax.semilogy(
            data.tdip,
            ed_amp,
            color="#8C579C",
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
            #label=r"$D_{\rm eq}$",
            label=r"$\sqrt{(g_1^1)^2+(h_1^1)^2}$",
        )

    ax.axhline(
        0,
        linestyle="--",
        alpha=0.4,
    )

    ax.set_ylabel(ylabel)
    ax.set_xlim(time_limits)

    if set_xlabel:
        ax.set_xlabel("Time")

    # D_eq = sqrt((g_1^1)^2 + (h_1^1)^2).
    ax.legend(
        loc="lower left", ncol=2, frameon=False,
        columnspacing=1.2, handlelength=1.8,
    )

def plot_equatorial_dipole_orientation_panel(
    ax: Axes,
    data: TimeseriesData,
    time_limits: tuple[float, float],
    *,
    set_xlabel: bool,
    ylabel: str = r"$\phi_{\mathrm{ED}}$ (deg)",
    fit_xlim: tuple[float, float] | None = None,
) -> None:
    """Plot ED orientation and optionally measure its azimuthal drift rate."""

    if (
        len(data.tdip) > 0
        and len(data.g11) > 0
        and len(data.h11) > 0
    ):
        # Raw phase in radians: (-pi, pi]
        phi_raw = np.arctan2(data.h11, data.g11)

        # ------------------------------------------------------------
        # Wrapped phase for plotting: [0, 360)
        # ------------------------------------------------------------
        phi_ed = np.mod(np.degrees(phi_raw), 360.0)

        # Break lines across the 0/360 branch cut
        phi_plot = phi_ed.copy()
        jumps = np.abs(np.diff(phi_ed)) > 180.0
        phi_plot[1:][jumps] = np.nan

        ax.plot(
            data.tdip,
            phi_plot,
            alpha=0.7,
            color=DEFAULT_COLORS["ED_orientation"],
        )

        # ------------------------------------------------------------
        # Unwrapped phase for measuring the drift rate
        # ------------------------------------------------------------
        phi_unwrapped = np.degrees(np.unwrap(phi_raw))

        if fit_xlim is not None:
            tmin, tmax = fit_xlim

            mask = (
                (data.tdip >= tmin)
                & (data.tdip <= tmax)
            )
            if np.count_nonzero(mask) >= 2:
                omega_ed, phi0 = np.polyfit(
                    data.tdip[mask],
                    phi_unwrapped[mask],
                    1,
                )

                drift_period = 360.0 / abs(omega_ed)

                ax.text(
                    0.02,
                    0.05,
                    (
                        rf"$\omega_{{\mathrm{{ED}}}} = {omega_ed:.2f}^\circ / \tau_\eta$"
                        "\n"
                        rf"$T_{{\mathrm{{drift}}}} = {drift_period:.3f}$"
                    ),
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=12,
                )
            

    ax.set_ylabel(ylabel)
    ax.set_xlim(time_limits)
    ax.set_ylim(0, 360)
    ax.set_yticks([0, 90, 180, 270, 360])

    if set_xlabel:
        ax.set_xlabel("Time")

def plot_dipole_amplitudes_panel(
    ax: Axes,
    data: TimeseriesData,
    time_limits: tuple[float, float],
    *,
    set_xlabel: bool,
    ylabel: str = "Dipole moment",
) -> None:
    """Plot axial- and equatorial-dipole amplitudes."""

    if (
        len(data.tdip) > 0
        and len(data.g10) > 0
        and len(data.g11) > 0
        and len(data.h11) > 0
    ):
        axial_dipole = np.abs(data.g10)
        equatorial_dipole = np.sqrt(
            data.g11**2 + data.h11**2
        )

        ax.semilogy(
            data.tdip,
            axial_dipole,
            label=r"$D_{\mathrm{AD}} = g_1^0$",
            alpha=0.7,
        )

        ax.semilogy(
            data.tdip,
            equatorial_dipole,
            label=r"$D_{\mathrm{ED}} = \sqrt{(g_1^1)^2+(h_1^1)^2}$",
            alpha=0.7,
        )

    ax.set_ylabel(ylabel)
    ax.set_xlim(time_limits)

    if set_xlabel:
        ax.set_xlabel("Time")

    ax.legend()

def plot_dissipation_panel(
    ax: Axes,
    data: TimeseriesData,
    time_limits: tuple[float, float],
) -> None:
    """Plot available viscous and ohmic dissipation series."""
    if len(data.tkin_dis) > 0:
        ax.plot(
            data.tkin_dis,
            data.Ek * data.kin_dis_total,
            alpha=0.7,
            color=DEFAULT_COLORS["viscous"],
            label="Viscous dissipation",
        )

    if len(data.tmag_dis) > 0:
        ax.plot(
            data.tmag_dis,
            data.mag_dis_total,
            alpha=0.7,
            color=DEFAULT_COLORS["ohmic"],
            label="Ohmic dissipation",
        )

    ax.set_ylabel("Dissipation")
    ax.set_xlabel("Time")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)
    ax.legend()



def plot_hydro_kinetic_panel(
    ax: Axes,
    data: HydroTimeseriesData,
    diagnostics: HydroDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Plot hydro kinetic energy."""
    ax.plot(
        data.tkin,
        diagnostics.physical_kinetic_energy,
        color=DEFAULT_COLORS["kinetic"],
        label=r"$\mathcal{E}_{kin}$",
    )

    ax.set_title(
        rf"Hydro, $E: {data.Ek:.1e}, Ra: {data.Ra:.2e}, "
        rf"(N,L,M): ({data.N},{data.L},{data.M})$"
    )
    ax.set_ylabel("Energy density")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.legend()

def plot_hydro_thermal_panel(
    ax: Axes,
    data: HydroTimeseriesData,
    diagnostics: HydroDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
    *,
    set_xlabel: bool,
) -> None:
    """Plot scaled thermal perturbation energy."""
    ax.plot(
        data.ttem,
        data.Ek * diagnostics.thermal_perturbation,
        color=DEFAULT_COLORS["temperature"],
        label=r"$E\mathcal{E}_{t}$",
    )

    ax.set_ylabel("Energy density")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)

    if ylim is not None:
        ax.set_ylim(ylim)

    if set_xlabel:
        ax.set_xlabel("Time")

    ax.legend()

def plot_hydro_dissipation_panel(
    ax: Axes,
    data: HydroTimeseriesData,
    time_limits: tuple[float, float],
) -> None:
    """Plot viscous dissipation."""
    if len(data.tkin_dis) > 0:
        ax.plot(
            data.tkin_dis,
            data.Ek * data.kin_dis_total,
            alpha=0.7,
            color=DEFAULT_COLORS["viscous"],
            label="Viscous dissipation",
        )

    ax.set_ylabel("Dissipation")
    ax.set_xlabel("Time")
    ax.set_yscale("log")
    ax.set_xlim(time_limits)
    ax.legend()


# populate figures

def populate_timeseries_figure(
    axes: Sequence[Axes],
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Populate every panel in the standard time-series figure."""
    expected_count = 5 if data.has_dissipation else 4

    if len(axes) != expected_count:
        raise ValueError(
            f"Expected {expected_count} axes, received {len(axes)}"
        )

    plot_kinetic_energy_panel(
        axes[0],
        data,
        diagnostics,
        time_limits,
        ylim=ylim,
    )

    plot_magnetic_energy_panel(
        axes[1],
        data,
        diagnostics,
        time_limits,
        ylim=ylim,
    )

    plot_dipolarity_panel(
        axes[2],
        data,
        time_limits,
    )

    plot_dipole_angle_panel(
        axes[3],
        data,
        diagnostics,
        time_limits,
        set_xlabel=not data.has_dissipation,
    )

    if data.has_dissipation:
        plot_dissipation_panel(
            axes[4],
            data,
            time_limits,
        )



def populate_dipolarity_figure(
    axes: Sequence[Axes],
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Populate compact 3-panel plot: energies, dipoles, dipolarity + tilt."""
    if len(axes) != 3:
        raise ValueError(f"Expected 3 axes, received {len(axes)}")

    plot_magnetic_kinetic_energy_panel(
        axes[0], data, diagnostics, time_limits, ylim=ylim,
    )
    plot_dipole_components_panel(
        axes[1], data, time_limits, set_xlabel=False,
    )
    plot_dipolarity_tilt_panel(
        axes[2], data, diagnostics, time_limits, set_xlabel=True,
    )


def populate_dipolarity_figure_four_panel(
    axes: Sequence[Axes],
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Retain the original four-panel population routine for reuse."""
    if len(axes) != 4:
        raise ValueError(f"Expected 4 axes, received {len(axes)}")
    plot_magnetic_energy_panel(
        axes[0], data, diagnostics, time_limits, ylim=ylim,
    )
    plot_dipolarity_panel(
        axes[1], data, time_limits, ylabel=r"$f_{\mathrm{dip}}$",
    )
    plot_dipole_components_panel(
        axes[2], data, time_limits, set_xlabel=False,
    )
    plot_dipole_angle_panel(
        axes[3], data, diagnostics, time_limits, set_xlabel=True,
        ylabel=r"$\theta$ (deg)",
    )


def populate_equatorial_dipole_figure(
    axes: Sequence[Axes],
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Populate the equatorial-dipole evolution figure."""
    # if len(axes) != 1:
    #     raise ValueError(
    #         f"Expected 1 axis, received {len(axes)}"
        # )
    # # (a) Magnetic energy
    # plot_magnetic_energy_panel(
    #     axes[0],
    #     data,
    #     diagnostics,
    #     time_limits,
    #     ylim=ylim,
    # )

    # plot_dipolarity_panel(
    #     axes[1],
    #     data,
    #     time_limits,
    #     ylabel=r"$f_{\mathrm{dip}}$",
    # )

    # (b) Axial vs equatorial dipole amplitudes
    # plot_dipole_amplitudes_panel(
    #     axes[0],
    #     data,
    #     time_limits,
    #     set_xlabel=False,
    # )

    # # (c) Dipole tilt angle
    # plot_dipole_angle_panel(
    #     axes[3],
    #     data,
    #     diagnostics,
    #     time_limits,
    #     set_xlabel=False,
    #     ylabel=r"$\theta$ (deg)",
    # )

    # (d) Equatorial-dipole orientation
    plot_equatorial_dipole_orientation_panel(
        axes,
        data,
        time_limits,
        set_xlabel=True,
        ylabel=r"$\phi_{\mathrm{ED}}$ (deg)",
        fit_xlim=(1.0, 10), # 
    )   

def populate_hydro_timeseries_figure(
    axes: Sequence[Axes],
    data: HydroTimeseriesData,
    diagnostics: HydroDiagnostics,
    time_limits: tuple[float, float],
    ylim=None,
) -> None:
    """Populate the standard hydro time-series figure."""
    expected_count = 3 if data.has_dissipation else 2

    if len(axes) != expected_count:
        raise ValueError(
            f"Expected {expected_count} axes, received {len(axes)}"
        )

    plot_hydro_kinetic_panel(
        axes[0],
        data,
        diagnostics,
        time_limits,
        ylim=ylim,
    )

    plot_hydro_thermal_panel(
        axes[1],
        data,
        diagnostics,
        time_limits,
        ylim=ylim,
        set_xlabel=not data.has_dissipation,
    )

    if data.has_dissipation:
        plot_hydro_dissipation_panel(
            axes[2],
            data,
            time_limits,
        )


def plot_phase_space(cases, *, labels=None, color_by="density", bins=100,
                     max_points=20_000, axes=None, density_sigma=0.0):
    """Plot one PhaseSpaceData object or a sequence of cases on shared axes.

    color_by is "density", "g10", "tilt", or "time". Density uses every sample
    with positive time weight. Scatter plots select points across elapsed time
    and share a color scale across cases. Optionally supply one Axes per case.
    density_sigma is the Gaussian smoothing width in histogram bins.
    The default zero leaves the time-weighted histogram unchanged.
    Returns (figure, data axes).
    """
    from matplotlib.colors import Normalize
    from scipy.ndimage import gaussian_filter

    from .timeseries_diagnostics import PhaseSpaceData

    if isinstance(cases, PhaseSpaceData):
        cases = [cases]
    else:
        cases = list(cases)
    if not cases or (labels is not None and len(labels) != len(cases)):
        raise ValueError("Provide at least one case and one label per case if using labels")
    if color_by not in ("density", "g10", "tilt", "time"):
        raise ValueError("color_by must be density, g10, tilt, or time")
    if bins < 1 or max_points < 2:
        raise ValueError("bins must be positive and max_points must be at least two")

    xmin = min(0.25, *(case.x.min() for case in cases))
    xmax = max(0.40, *(case.x.max() for case in cases))
    ymin = min(0.0, *(case.dipolarity.min() for case in cases))
    ymax = max(1.0, *(case.dipolarity.max() for case in cases))

    if color_by == "density":
        if not np.isfinite(density_sigma) or density_sigma < 0:
            raise ValueError("density_sigma must be finite and nonnegative")
        xedges = np.linspace(xmin, xmax, bins + 1)
        yedges = np.linspace(ymin, ymax, bins + 1)
        densities = []
        for case in cases:
            if case.time_weights.sum() <= 0:
                raise ValueError("Density requires at least one valid time interval per case")
            density, _, _ = np.histogram2d(
                case.x, case.dipolarity, bins=(xedges, yedges),
                weights=case.time_weights, density=True,
            )
            if density_sigma > 0:
                density = gaussian_filter(density, sigma=density_sigma, mode="reflect")
            densities.append(density)
        norm = Normalize(0, max(density.max() for density in densities))
        cmap, color_label = "viridis", "Time-weighted density"
    else:
        values = [getattr(case, color_by) for case in cases]
        finite = [value[np.isfinite(value)] for value in values]
        finite = [value for value in finite if value.size]
        if not finite:
            raise ValueError(f"No finite values for {color_by}")
        if color_by == "g10":
            bound = max(np.abs(value).max() for value in finite) or 1.0
            norm, cmap, color_label = Normalize(-bound, bound), "RdBu_r", r"$g_{10}$"
        elif color_by == "tilt":
            norm, cmap, color_label = Normalize(0, 180), "viridis", "Dipole tilt (°)"
        else:
            norms = (min(value.min() for value in finite), max(value.max() for value in finite))
            norm, cmap, color_label = Normalize(*norms), "viridis", "Simulation time"

    if axes is None:
        fig, grid = plt.subplots(
            1, len(cases), sharex=True, sharey=True, squeeze=False,
            figsize=(5.4 * len(cases) + 0.6, 4.6), layout="constrained",
        )
        axes = grid[0]
    else:
        axes = np.atleast_1d(axes).ravel()
        if len(axes) != len(cases):
            raise ValueError("Provide one Axes per case")
        fig = axes[0].figure
        if any(ax.figure is not fig for ax in axes):
            raise ValueError("All axes must belong to the same figure")
    for index, (ax, case) in enumerate(zip(axes, cases)):
        ax.axvspan(0.25, 0.40, color="0.75", alpha=0.25, zorder=2)
        if color_by == "density":
            density = np.ma.masked_equal(densities[index].T, 0)
            artist = ax.pcolormesh(xedges, yedges, density, cmap=cmap, norm=norm,
                                   rasterized=True)
        else:
            points = np.flatnonzero(np.isfinite(values[index]))
            if points.size > max_points:
                time = case.time[points]
                target = np.linspace(time[0], time[-1], max_points)
                points = points[np.unique(np.searchsorted(time, target))]
            artist = ax.scatter(case.x[points], case.dipolarity[points],
                                c=values[index][points], s=6, linewidths=0,
                                cmap=cmap, norm=norm, rasterized=True, zorder=3)
        ax.axvline(0.40, color="0.45", linestyle="--", linewidth=0.8)
        ax.set(xlabel=r"$Ro\,E^{-1/3}$", xlim=(xmin, xmax), ylim=(ymin, ymax))
        if labels is not None:
            ax.set_title(labels[index])
    axes[0].set_ylabel(r"$f_{\mathrm{dip}}$")
    colorbar = fig.colorbar(artist, ax=axes)
    colorbar.set_label(color_label, fontsize=15)
    colorbar.ax.tick_params(labelsize=14)
    return fig, axes
