import numpy as np
import pytest

from quicc_dynavis.timeseries_diagnostics import compute_phase_space, load_phase_space
from quicc_dynavis.timeseries_plotting import plot_phase_space


def test_alignment_and_time_weighted_density():
    time = np.array([0.0, 1.0, 4.0])
    ek, pm = 1e-6, 0.1
    raw = np.array([1.0, 9.0])
    result = compute_phase_space(
        [0, 4], raw, time, [0.1, 0.5, 0.9], [1, 0, -1], [0, 1, 0], [0, 0, 0],
        Ek=ek, Pm=pm,
    )
    eta = ek / pm
    expected = 2 * ek**(-1 / 3) * np.sqrt(eta * (eta * raw))
    np.testing.assert_allclose(result.x, np.interp(time, [0, 4], expected))
    np.testing.assert_allclose(result.time_weights, [0.5, 2.0, 1.5])
    np.testing.assert_allclose(result.tilt, [0, 90, 180])
    fig, axes = plot_phase_space([result, result], bins=2)
    density = axes[0].collections[0].get_array().filled(0)
    area = np.ptp(axes[0].get_xlim()) * np.ptp(axes[0].get_ylim()) / 4
    assert density.sum() * area == pytest.approx(1)
    fig.canvas.draw()


def test_numeric_restart_order_and_overlap(tmp_path):
    header = "# header\n" * 3
    for run, times in [(0, [0, 1]), (2, [1, 2]), (10, [1, 3]), (11, [1, 2])]:
        folder = tmp_path / f"run{run}"
        folder.mkdir()
        (folder / "parameters.cfg").write_text(
            "<ekman>1e-6</ekman>\n<magnetic_prandtl>0.1</magnetic_prandtl>\n"
        )
        (folder / "kinetic_energy.dat").write_text(
            header + "".join(f"{t} 1 0 1\n" for t in times)
        )
        (folder / "magnetic_dipolarity.dat").write_text(
            header + "".join(f"{t} 0.5 {run} 0 0\n" for t in times)
        )
    result = load_phase_space(tmp_path)
    np.testing.assert_array_equal(result.time, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.g10, [0, 0, 2, 10])


def test_gap_between_retained_dipole_samples():
    result = compute_phase_space(
        [0, 1, 5, 6], [1, 1, 1, 1], [0, 1, 2, 5, 6],
        [0.5]*5, [1]*5, [0]*5, [0]*5, Ek=1e-6, Pm=0.1, max_gap=2,
    )
    np.testing.assert_array_equal(result.time, [0, 1, 5, 6])
    np.testing.assert_array_equal(result.time_weights, [0.5]*4)

    result = compute_phase_space(
        [0, 1, 5, 6], [1, 1, 1, 1], [1, 5],
        [0.5, 0.5], [1, 1], [0, 0], [0, 0], Ek=1e-6, Pm=0.1, max_gap=2,
    )
    np.testing.assert_array_equal(result.time_weights, [0, 0])
