import csv

import numpy as np
import pytest

from quicc_dynavis import spectra
from quicc_dynavis.io import avgSpectra_new, avg_l_spectrum
from quicc_dynavis.summary import update_dynamo_summary_spectra


def write_snapshot(root, field, time, degrees, orders):
    run = root / f"run{time}"
    run.mkdir(exist_ok=True)
    for axis, modes in (("l", degrees), ("m", orders)):
        with (run / f"{field}_{axis}.dat").open("w") as stream:
            print("# time:", time, file=stream)
            for mode in modes:
                energy = mode + time
                values = [mode, 3 * energy]
                if field != "temperature":
                    values.extend([energy, 2 * energy])
                print(*values, file=stream)


@pytest.mark.parametrize("field", ["kinetic", "magnetic", "temperature"])
@pytest.mark.parametrize("sizes", [(3, 5), (5, 3), (3, 3)])
def test_average(tmp_path, field, sizes):
    for t, size in enumerate(sizes, 1):
        write_snapshot(tmp_path, field, t, range(size), range(size - 1))
    write_snapshot(tmp_path, field, 3, [0], [0])  # excluded endpoint
    result = avgSpectra_new(tmp_path, field, 0, 3)
    degree_only = avg_l_spectrum(tmp_path, field, 0, 3)
    np.testing.assert_array_equal(degree_only[0], [0, 1, 2])
    for axis, modes in enumerate((np.arange(3), np.arange(2))):
        np.testing.assert_array_equal(result[axis], modes + axis)
        for i, factor in enumerate((3, 1, 2)):
            values = result[2 + axis * 3 + i]
            if field == "temperature" and i:
                assert values is None and degree_only[i + 1] is None
            else:
                np.testing.assert_allclose(values, factor * (modes + 1.5))
                if axis == 0:
                    np.testing.assert_allclose(degree_only[i + 1], values)


def test_sparse_modes_plot_and_summary(tmp_path, monkeypatch):
    for field in ("kinetic", "magnetic"):
        write_snapshot(tmp_path, field, 1, [0, 1, 2, 4, 6], [0, 1, 3])
        write_snapshot(tmp_path, field, 2, [4, 0, 2, 5], [3, 2, 0])
    l, m, total, _, _, mtot, _, _ = avgSpectra_new(tmp_path, "kinetic", 0, 3)
    np.testing.assert_array_equal(l, [0, 2, 4])
    np.testing.assert_array_equal(m, [1, 4])
    np.testing.assert_allclose(total, [4.5, 10.5, 16.5])
    np.testing.assert_allclose(mtot, [4.5, 13.5])
    monkeypatch.setattr(spectra, "input_params_from_path", lambda _: (1e-4, 1, 100))
    _, _, _, diagnostics = spectra.plot_spectra_km(
        str(tmp_path), tmp_path, mode="average", show=False, ref_scaling=True
    )
    path = tmp_path / "summary.csv"
    path.write_text("q,Ra,Ek,Pm,Pr,E0mag,Ro\n1,100,1e-4,1,1,2,0.2\n")
    update_dynamo_summary_spectra(
        path, 1, 100, 1e-4, diagnostics.flow_degree, Pm=1, Pr=1, E0mag=2
    )
    with path.open() as stream:
        row = next(csv.DictReader(stream))
    degree = (2 * 10.5 + 4 * 16.5) / 31.5
    np.testing.assert_allclose(
        [float(row[k]) for k in ("flow_degree", "degree_over_pi", "local_Ro")],
        [degree, degree / np.pi, 0.2 * degree / np.pi], rtol=5e-6,
    )
