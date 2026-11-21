from __future__ import annotations

from pathlib import Path

import matplotlib
import netCDF4 as nc
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src.comparison import (
    SectionComparison,
    acc_com_by_bh,
    compare_borehole_logs,
    print_comparison_table,
)


def _create_sample_nc(path: Path) -> Path:
    with nc.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("z", 6)
        ds.createDimension("y", 3)
        ds.createDimension("x", 3)
        x = ds.createVariable("x", np.float32, ("x",))
        y = ds.createVariable("y", np.float32, ("y",))
        z = ds.createVariable("z", np.float32, ("z",))
        lito = ds.createVariable("Lithology", "i4", ("z", "y", "x"), fill_value=-9999)
        ent = ds.createVariable(
            "Information Entropy", np.float32, ("z", "y", "x"), fill_value=-9999
        )
        x[:] = [100.0, 200.0, 300.0]
        y[:] = [400.0, 500.0, 600.0]
        z[:] = [0.0, -1.0, -2.0, -3.0, -4.0, -5.0]
        lito[:, :, :] = np.arange(6, dtype=np.int32)[:, None, None]
        ent[:, :, :] = np.linspace(0.0, 1.0, 6, dtype=np.float32)[:, None, None]
    return path


def test_acc_com_by_bh_and_table(tmp_path: Path) -> None:
    rows = []
    for i in range(10):
        rows.append(
            {
                "Location ID": f"BH{i}",
                "Easting": float(i * 10),
                "Northing": float(i * 5),
                "Ground Level": 0.0,
                "Depth Top": 0.0,
                "Depth Base": 2.0,
                "Legend Code": 1,
            }
        )
        rows.append(
            {
                "Location ID": f"BH{i}",
                "Easting": float(i * 10),
                "Northing": float(i * 5),
                "Ground Level": 0.0,
                "Depth Top": 2.0,
                "Depth Base": 4.0,
                "Legend Code": 2,
            }
        )
    csv_path = tmp_path / "bh.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = acc_com_by_bh(10.0, csv_path, ["knn", "rf"], random_state=42)
    assert set(res.keys()) == {"KNN", "RF"}
    for metrics in res.values():
        assert 0.0 <= metrics["Train Acc"] <= 1.0
        assert 0.0 <= metrics["Test Acc"] <= 1.0
        assert -1.0 <= metrics["Kappa (Test)"] <= 1.0

    table = print_comparison_table({10.0: res}, ["knn", "rf", "svm"])
    assert "| Delta |" in table
    assert "| 10.0 |" in table


def test_compare_borehole_logs_headless(tmp_path: Path) -> None:
    nc_path = _create_sample_nc(tmp_path / "model.nc")
    csv_path = tmp_path / "obs.csv"
    pd.DataFrame(
        {
            "Easting": [100.0, 100.0, 200.0, 200.0],
            "Northing": [400.0, 400.0, 500.0, 500.0],
            "Legend Code": [1, 2, 2, 3],
        }
    ).to_csv(csv_path, index=False)

    out_png = tmp_path / "compare.png"
    compare_borehole_logs(nc_path, csv_path, z_slice=None, show=False, save_path=out_png)
    assert out_png.exists()


def test_section_comparison_workflow(tmp_path: Path) -> None:
    nc_path = _create_sample_nc(tmp_path / "model.nc")
    bh_csv = tmp_path / "bh.csv"
    pd.DataFrame(
        {
            "Location ID": ["BH1", "BH2"],
            "Easting": [100.0, 200.0],
            "Northing": [400.0, 500.0],
            "Ground Level": [0.0, 0.0],
            "Depth Top": [0.0, 0.0],
            "Depth Base": [5.0, 5.0],
            "Legend Code": [1, 2],
        }
    ).to_csv(bh_csv, index=False)

    bh_out = tmp_path / "pred_bh.csv"
    sec_out = tmp_path / "pred_sec.csv"
    with nc.Dataset(nc_path) as ds:
        df_bh = SectionComparison.extract_predicted_borehole(ds, bh_csv, bh_out)
        df_sec = SectionComparison.extract_predicted_section(ds, bh_csv, sec_out)

    assert len(df_bh) == 12
    assert len(df_sec) == 12
    assert "Water" in set(df_bh["Lithology"])
    assert "Grade III-I rocks" in set(df_bh["Lithology"])

    sec_plane, ent_plane = SectionComparison.extract_section_planes(df_sec, skip_layers=1)
    assert sec_plane.shape == (5, 2)
    assert ent_plane.shape == (5, 2)

    sec_png = tmp_path / "section.png"
    SectionComparison.plot_section_planes(
        [sec_plane], [ent_plane], extent=[0, 100, -5, 0], show=False, save_path=sec_png
    )
    assert sec_png.exists()

    ent_png = tmp_path / "entropy.png"
    pt_csv = tmp_path / "pt_check.csv"
    SectionComparison.plot_entropy_plane_for_boreholes(
        df_bh,
        ["BH1", "BH2"],
        pt_check_csv=pt_csv,
        show_plot=False,
        skip_layers=1,
        save_path=ent_png,
    )
    assert ent_png.exists()
    assert pt_csv.exists()
