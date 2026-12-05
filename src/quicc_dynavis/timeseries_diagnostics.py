"""Diagnostic calculations for QuICC dynamo time series."""

from dataclasses import dataclass

import numpy as np

from .timeseries_data import TimeseriesData, HydroTimeseriesData


@dataclass
class DynamoDiagnostics:
    """Time-averaged diagnostics derived from one simulation case."""

    time_start: float
    time_end: float
    time_span: float

    averaging_start: float
    averaging_end: float
    averaging_span: float

    averaging_start_index: int
    
    mean_rossby: float

    physical_kinetic_energy: np.ndarray
    thermal_perturbation: np.ndarray
    dipole_angle: np.ndarray

    initial_magnetic_energy: float
    mean_kinetic_energy: float
    mean_magnetic_energy: float
    mean_dEm_dt: float #new added to compute the time derivative of magnetic energy
    mean_thermal_perturbation: float
    mean_nusselt: float

    magnetic_reynolds_number: float
    elsasser_number: float

    mean_dipolarity: float
    relative_std_dipolarity: float

    dynamo_active: bool
    excursion: bool
    reversal: bool

    mean_viscous_dissipation: float
    mean_ohmic_dissipation: float
    ohmic_fraction: float

    vel_dis_length_scale: float
    mag_dis_length_scale: float




def _averaging_start_index(time: np.ndarray, fraction: float = 0.3) -> int:
    """Return the first index after the initial fraction of a time interval."""
    if len(time) == 0:
        raise ValueError("Cannot determine averaging interval from an empty time array")

    if len(time) == 1:
        return 0

    threshold = time[0] + fraction * (time[-1] - time[0])
    indices = np.flatnonzero(time >= threshold)

    if len(indices) == 0:
        return 0

    return int(indices[0])


def _mean_after_start(values: np.ndarray, start_index: int) -> float:
    """Return the mean from start_index onward, or NaN for missing data."""
    if values is None or len(values) == 0:
        return float("nan")

    return float(np.mean(values[start_index:]))


def _compute_dipole_angle(
    g10: np.ndarray,
    g11: np.ndarray,
    h11: np.ndarray,
) -> np.ndarray:
    """Compute dipole tilt angle in degrees."""
    denominator = np.sqrt(g10**2 + g11**2 + h11**2)

    ratio = np.divide(
        g10,
        denominator,
        out=np.full_like(g10, np.nan, dtype=float),
        where=denominator > 0,
    )

    ratio = np.clip(ratio, -1.0, 1.0)
    return np.degrees(np.arccos(ratio))


def _detect_excursion(dipole_angle: np.ndarray) -> bool:
    """Return whether the dipole crosses 90 degrees."""
    valid = dipole_angle[np.isfinite(dipole_angle)]

    if len(valid) < 2:
        return False

    below = valid[:-1] < 90.0
    above_next = valid[1:] >= 90.0

    above = valid[:-1] > 90.0
    below_next = valid[1:] <= 90.0

    return bool(np.any((below & above_next) | (above & below_next)))


def _detect_reversal(
    dipole_angle: np.ndarray,
    mean_dipolarity: float,
    dipolarity_threshold: float = 0.30,
) -> bool:
    """Apply the current empirical reversal criterion."""
    valid = dipole_angle[np.isfinite(dipole_angle)]

    if len(valid) == 0:
        return False

    excursion = _detect_excursion(valid)

    return bool(
        excursion
        and np.max(valid) > 150.0
        and np.min(valid) < 30.0
        and mean_dipolarity > dipolarity_threshold
    )


def compute_dynamo_diagnostics(
    data: TimeseriesData,
    averaging_fraction: float = 0.3,
    dynamo_energy_threshold: float = 6e-4,
    dynamo_rm_threshold: float = 30.0,
) -> DynamoDiagnostics:
    """Compute dynamo diagnostics from raw time-series data."""

    #time span of the simulation
    time_start = float(data.tkin[0])
    time_end = float(data.tkin[-1])
    time_span = time_end - time_start 

    # time index to start averaging, based on the specified fraction of the total time span
    start_index = _averaging_start_index(
        data.tkin,
        fraction=averaging_fraction,
    )

    #averaging time span, from the start index to the end of the simulation
    averaging_start = float(data.tkin[start_index])
    averaging_end = time_end
    averaging_span = averaging_end - averaging_start
    

    physical_kinetic_energy = np.asarray(
        data.kin_total,
        dtype=float,
    ).copy()

    if data.Pm != 0 and data.Pr != 0:
        physical_kinetic_energy *= data.Ek / data.Pm

    thermal_perturbation = (
        3.0 / 5.0
        * (data.q * data.Ra) ** 2
        * data.tem_total
    )

    dipole_angle = _compute_dipole_angle(
        data.g10,
        data.g11,
        data.h11,
    )

    initial_magnetic_energy = (
        float(data.mag_total[0])
        if len(data.mag_total) > 0
        else float("nan")
    )

    mean_kinetic_energy = _mean_after_start(
        physical_kinetic_energy,
        start_index,
    )
    mean_magnetic_energy = _mean_after_start(
        data.mag_total,
        start_index,
    )

    if len(data.mag_total) > 1:
        dEm_dt = 0.5 * 4/3 * np.pi * np.gradient(
            data.mag_total,
            data.tmag,
        )
        mean_dEm_dt = _mean_after_start(
            dEm_dt,
            start_index,
        )
    else:
        mean_dEm_dt = float("nan")

    mean_thermal_perturbation = _mean_after_start(
        thermal_perturbation,
        start_index,
    )
    mean_nusselt = _mean_after_start(
        data.nusselt,
        start_index,
    )
    mean_dipolarity = _mean_after_start(
        data.fdip,
        start_index,
    )

    if np.isfinite(mean_dipolarity) and mean_dipolarity != 0:
        relative_std_dipolarity = float(
            np.std(data.fdip[start_index:]) / mean_dipolarity
        )
    else:
        relative_std_dipolarity = float("nan")
    

    # Rm is sqrt of Ekin independent of Ek and Pm, so we can use the raw kinetic energy time series
    magnetic_reynolds_number = float(
        np.sqrt(np.mean(data.kin_total[start_index:]))
    )
     
    # compue Rossby number based on mean Rm
    if data.Pm != 0 and data.Pr != 0:
        mean_rossby = 2*magnetic_reynolds_number * data.Ek / data.Pm
    
    else:
        #else return nan
        mean_rossby = np.nan

    elsasser_number = 2.0 * mean_magnetic_energy

    final_magnetic_energy = (
        float(data.mag_total[-1])
        if len(data.mag_total) > 0
        else float("nan")
    )

    dynamo_active = bool(
        np.isfinite(final_magnetic_energy)
        and final_magnetic_energy >= dynamo_energy_threshold
        and magnetic_reynolds_number >= dynamo_rm_threshold
    )

    dipole_angle_subset = dipole_angle[start_index:]
    excursion = _detect_excursion(dipole_angle_subset)
    reversal = _detect_reversal(
        dipole_angle_subset,
        mean_dipolarity,
    )

    if len(data.kin_dis_total) > 0:
        mean_viscous_dissipation = float(
            data.Ek * np.mean(data.kin_dis_total)
        )
    else:
        mean_viscous_dissipation = float("nan")

    if len(data.mag_dis_total) > 0:
        # mean_ohmic_dissipation = float(
        #     2 *4/3 * np.pi * np.mean(data.mag_dis_total)
        # )
        mean_ohmic_dissipation = float(
            2 * 4/3 * np.pi
            * _mean_after_start(
                data.mag_dis_total,
                start_index,
            )
        )
    else:
        mean_ohmic_dissipation = float("nan")

    mean_viscous_dissipation = float(
        data.Ek
        * _mean_after_start(
            data.kin_dis_total,
            start_index,
        )
    )
    
    total_dissipation = (
        mean_viscous_dissipation
        + mean_ohmic_dissipation
    )

    if np.isfinite(total_dissipation) and total_dissipation > 0:
        ohmic_fraction = mean_ohmic_dissipation / total_dissipation
    else:
        ohmic_fraction = float("nan")

    if (
        np.isfinite(mean_viscous_dissipation)
        and mean_viscous_dissipation > 0
        and np.isfinite(mean_kinetic_energy)
    ):
        vel_dis_length_scale = float(
            # sqrt(2*V) 
            np.sqrt(
            (2*4/3*np.pi)*_mean_after_start(data.kin_total,start_index,)
                / _mean_after_start(data.kin_dis_total,start_index,)
            )
        )
    else:
        vel_dis_length_scale = float("nan")

    if (
        np.isfinite(mean_ohmic_dissipation)
        and mean_ohmic_dissipation > 0
        and np.isfinite(mean_magnetic_energy)
    ):
        mag_dis_length_scale = float(
            np.sqrt(
                 np.sqrt(
                 (2*4/3*np.pi)*_mean_after_start(data.mag_total,start_index,)
                / _mean_after_start(data.mag_dis_total,start_index,)
            )
            )
        )
    else:
        mag_dis_length_scale = float("nan")


    return DynamoDiagnostics(
        time_start = time_start,
        time_end = time_end,
        time_span = time_span,
        averaging_start = averaging_start,
        averaging_end = averaging_end,
        averaging_span = averaging_span,
        averaging_start_index=start_index,
        mean_rossby=mean_rossby,
        physical_kinetic_energy=physical_kinetic_energy,
        thermal_perturbation=thermal_perturbation,
        dipole_angle=dipole_angle,
        initial_magnetic_energy=initial_magnetic_energy,
        mean_kinetic_energy=mean_kinetic_energy,
        mean_magnetic_energy=mean_magnetic_energy,
        mean_dEm_dt=mean_dEm_dt,# new added to compute the time derivative of magnetic energy
        mean_thermal_perturbation=mean_thermal_perturbation,
        mean_nusselt=mean_nusselt,
        magnetic_reynolds_number=magnetic_reynolds_number,
        elsasser_number=elsasser_number,
        mean_dipolarity=mean_dipolarity,
        relative_std_dipolarity=relative_std_dipolarity,
        dynamo_active=dynamo_active,
        excursion=excursion,
        reversal=reversal,
        mean_viscous_dissipation=mean_viscous_dissipation,
        mean_ohmic_dissipation=mean_ohmic_dissipation,
        ohmic_fraction=ohmic_fraction,
        vel_dis_length_scale=vel_dis_length_scale,
        mag_dis_length_scale=mag_dis_length_scale,
    )


def print_dynamo_diagnostics(
    data: TimeseriesData,
    diagnostics: DynamoDiagnostics,
) -> None:
    """Print a readable diagnostics report."""
    print("Input parameters:")
    print(f"Ek: {data.Ek}")
    print(f"Ra: {data.Ra}")
    print(f"q: {data.q}")
    print("-------------------------------")
    print("Output diagnostics:")
    print(
        "Magnetic Reynolds number Rm = "
        f"{diagnostics.magnetic_reynolds_number:.2f}"
    )
    print(
        "Time-averaged Rossby number = "
        f"{diagnostics.mean_rossby:.2e}"
    )
    print(
        "Time-averaged thermal perturbation = "
        f"{diagnostics.mean_thermal_perturbation:.2e}"
    )
    print(
        "Time-averaged kinetic energy = "
        f"{diagnostics.mean_kinetic_energy:.2e}"
    )
    print(
        "Time-averaged magnetic energy = "
        f"{diagnostics.mean_magnetic_energy:.2e}"
    )
    print(
        "Time-averaged dEm/dt = "
        f"{diagnostics.mean_dEm_dt:.3e}"
    )
    print(
        "Elsasser number Lambda = "
        f"{diagnostics.elsasser_number:.2e}"
    )
    print(
        "Time-averaged Nusselt number = "
        f"{diagnostics.mean_nusselt:.2e}"
    )
    print(
        "Time-averaged dipolarity = "
        f"{diagnostics.mean_dipolarity:.2e}"
    )
    print(
        "std(fdip)/mean(fdip) = "
        f"{diagnostics.relative_std_dipolarity:.2e}"
    )
    print(f"Dynamo active: {int(diagnostics.dynamo_active)}")
    print(f"Excursion: {int(diagnostics.excursion)}")
    print(f"Reversal: {int(diagnostics.reversal)}")
    print(
        "Viscous dissipation = "
        f"{diagnostics.mean_viscous_dissipation:.2e}"
    )
    print(
        "Ohmic dissipation = "
        f"{diagnostics.mean_ohmic_dissipation:.2e}"
    )
    print(
        "Fraction of ohmic dissipation = "
        f"{diagnostics.ohmic_fraction:.2e}"
    )
    print(
        "Typical velocity dissipation length scale = "
        f"{diagnostics.vel_dis_length_scale:.2e}"
    )
    print(
        "Typical magnetic disspation length scale = "
        f"{diagnostics.mag_dis_length_scale:.2e}"
    )






@dataclass
class HydroDiagnostics:
    """Time-averaged diagnostics for a hydro simulation."""

    averaging_start_index: int
    physical_kinetic_energy: np.ndarray
    thermal_perturbation: np.ndarray

    mean_kinetic_energy: float
    mean_thermal_perturbation: float
    mean_nusselt: float
    mean_viscous_dissipation: float


def compute_hydro_diagnostics(
    data: HydroTimeseriesData,
    averaging_fraction: float = 0.3,
) -> HydroDiagnostics:
    """Compute hydro time-series diagnostics."""
    start_index = _averaging_start_index(
        data.tkin,
        fraction=averaging_fraction,
    )

    physical_kinetic_energy = np.asarray(
        data.kin_total,
        dtype=float,
    ).copy()
    
    if data.Pm != 0 and data.Pr != 0:
        physical_kinetic_energy *= data.Ek / data.Pm

    thermal_perturbation = (
        3.0 / 5.0
        * (data.q * data.Ra) ** 2
        * data.tem_total
    )

    mean_kinetic_energy = _mean_after_start(
        physical_kinetic_energy,
        start_index,
    )

    mean_thermal_perturbation = _mean_after_start(
        thermal_perturbation,
        start_index,
    )

    mean_nusselt = _mean_after_start(
        data.nusselt,
        start_index,
    )

    if len(data.kin_dis_total) > 0:
        mean_viscous_dissipation = float(
            2 * 4/3*np.pi * data.Ek * np.mean(data.kin_dis_total)
        )
    else:
        mean_viscous_dissipation = float("nan")

    return HydroDiagnostics(
        averaging_start_index=start_index,
        physical_kinetic_energy=physical_kinetic_energy,
        thermal_perturbation=thermal_perturbation,
        mean_kinetic_energy=mean_kinetic_energy,
        mean_thermal_perturbation=mean_thermal_perturbation,
        mean_nusselt=mean_nusselt,
        mean_viscous_dissipation=mean_viscous_dissipation,
    )


def print_hydro_diagnostics(
    data: HydroTimeseriesData,
    diagnostics: HydroDiagnostics,
) -> None:
    """Print hydro diagnostics."""
    print("Input parameters:")
    print(f"Ek: {data.Ek}")
    print(f"Ra: {data.Ra}")
    print("-------------------------------")
    print("Output diagnostics:")
    print(
        "Time-averaged kinetic energy = "
        f"{diagnostics.mean_kinetic_energy:.2e}"
    )
    print(
        "Time-averaged thermal perturbation = "
        f"{diagnostics.mean_thermal_perturbation:.2e}"
    )
    print(
        "Time-averaged Nusselt number = "
        f"{diagnostics.mean_nusselt:.2e}"
    )
    print(
        "Viscous dissipation = "
        f"{diagnostics.mean_viscous_dissipation:.2e}"
    )

@dataclass(frozen=True)
class PhaseSpaceData:
    """Instantaneous diagnostics aligned to the dipolarity timestamps."""

    time: np.ndarray
    x: np.ndarray
    dipolarity: np.ndarray
    g10: np.ndarray
    tilt: np.ndarray
    time_weights: np.ndarray


def compute_phase_space(tkin, kinetic_energy_raw, tdip, fdip, g10, g11, h11,
                        *, Ek, Pm, time_window=None, max_gap=None):
    """Compute X = Ro Ek**(-1/3) at dipolarity times, without extrapolation.

    Times must be finite and strictly increasing. Time weights are trapezoidal
    weights over the retained samples. max_gap, in simulation time units,
    excludes interpolation across longer kinetic gaps and weighting across
    longer gaps in the aligned series.
    """
    if not (np.isfinite(Ek) and np.isfinite(Pm) and Ek > 0 and Pm > 0):
        raise ValueError("Ek and Pm must be finite and positive")
    if max_gap is not None and not (np.isfinite(max_gap) and max_gap > 0):
        raise ValueError("max_gap must be finite and positive")

    tkin, energy, tdip, fdip, g10, g11, h11 = (
        np.asarray(values, dtype=float)
        for values in (tkin, kinetic_energy_raw, tdip, fdip, g10, g11, h11)
    )
    for time in (tkin, tdip):
        if (time.ndim != 1 or time.size == 0 or not np.all(np.isfinite(time))
                or np.any(np.diff(time) <= 0)):
            raise ValueError("Time arrays must be nonempty, finite and strictly increasing")
    if energy.shape != tkin.shape or any(
        values.shape != tdip.shape for values in (fdip, g10, g11, h11)
    ):
        raise ValueError("Each diagnostic must match its time array")
    if not np.all(np.isfinite(energy) & (energy >= 0)):
        raise ValueError("Raw kinetic energy must be finite and nonnegative")

    xkin = 2 * Ek**(-1 / 3) * (Ek / Pm) * np.sqrt(energy)
    x = np.interp(tdip, tkin, xkin, left=np.nan, right=np.nan)
    keep = np.isfinite(x) & np.isfinite(fdip)
    if time_window is not None:
        start, stop = time_window
        if not (np.isfinite(start) and np.isfinite(stop) and start < stop):
            raise ValueError("time_window must contain increasing finite bounds")
        keep &= (tdip >= start) & (tdip <= stop)

    if max_gap is not None:
        right = np.minimum(np.searchsorted(tkin, tdip), len(tkin) - 1)
        left = np.maximum(right - 1, 0)
        keep &= (tdip == tkin[right]) | (tkin[right] - tkin[left] <= max_gap)

    # Only adjacent valid samples contribute time, including across restart seams.
    intervals = np.diff(tdip)
    valid_intervals = keep[:-1] & keep[1:]
    if max_gap is not None:
        valid_intervals &= intervals <= max_gap
        # A kinetic gap can lie entirely between two retained dipole samples.
        gap_starts = tkin[:-1][np.diff(tkin) > max_gap]
        gap_ends = tkin[1:][np.diff(tkin) > max_gap]
        valid_intervals &= (
            np.searchsorted(gap_starts, tdip[1:], side="left")
            == np.searchsorted(gap_ends, tdip[:-1], side="right")
        )
    half_dt = np.where(valid_intervals, intervals / 2, 0.0)
    weights = np.zeros_like(tdip)
    weights[:-1] += half_dt
    weights[1:] += half_dt
    if not np.any(keep):
        raise ValueError("No valid dipolarity samples in the shared time window")

    return PhaseSpaceData(
        tdip[keep], x[keep], fdip[keep], g10[keep],
        _compute_dipole_angle(g10[keep], g11[keep], h11[keep]), weights[keep]
    )


def load_phase_space(case_dir, *, time_window=None, max_gap=None):
    """Read the kinetic energy and dipolarity outputs needed for phase space."""
    from pathlib import Path

    from .io import F_read_dipolarity, F_read_energyQCC, get_parameters
    from .timeseries_utils import discover_run_folders

    runs = sorted(discover_run_folders(case_dir), key=lambda path: int(Path(path).name[3:]))
    if not runs:
        raise FileNotFoundError(f"No numbered runs found under {case_dir}")

    def read_series(filename, reader):
        parts = []
        last_time = -np.inf
        for run in runs:
            path = Path(run) / filename
            if not path.is_file():
                continue
            time, *columns = reader(path)
            if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
                raise ValueError(f"Times must be finite and strictly increasing in {path}")
            new = time > last_time
            if np.any(new):
                parts.append(tuple(values[new] for values in (time, *columns)))
                last_time = time[-1]
        if not parts:
            raise ValueError(f"No samples found for {filename} under {case_dir}")
        return tuple(np.concatenate(columns) for columns in zip(*parts))

    def read_kinetic(path):
        _, time, total, _, _ = F_read_energyQCC(path)
        return time, total

    Ek, Pm, *_ = get_parameters(Path(runs[0]) / "parameters.cfg", "no")
    tkin, kinetic_energy_raw = read_series("kinetic_energy.dat", read_kinetic)
    tdip, fdip, g10, g11, h11 = read_series("magnetic_dipolarity.dat", F_read_dipolarity)
    return compute_phase_space(
        tkin, kinetic_energy_raw, tdip, fdip, g10, g11, h11,
        Ek=Ek, Pm=Pm, time_window=time_window, max_gap=max_gap,
    )
