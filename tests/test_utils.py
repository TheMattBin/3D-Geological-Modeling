from __future__ import annotations

from pathlib import Path

import matplotlib
import netCDF4 as nc
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

matplotlib.use("Agg")

from src.utils import (
    GeoDataCombiner,
    GeoDataSeparator,
    GeoProfileVisualizer,
    model_hide_land,
    model_land_no_,
    model_land_no_SZ,
    predicted_soil_along_spt,
)


def test_combine_geo_spt_shearbox(tmp_path: Path) -> None:
    spt_csv = tmp_path / "spt.csv"
    shb_csv = tmp_path / "shb.csv"
    out_csv = tmp_path / "comb.csv"

    pd.DataFrame(
        {
            "Hole ID": ["H1", "H1"],
            "Depth Top": [0.0, 5.0],
            "Depth Base": [5.0, 10.0],
        }
    ).to_csv(spt_csv, index=False)
    pd.DataFrame(
        {
            "HOLE_ID": ["H1", "H1"],
            "SAMP_TOP": [2.5, 12.0],
            "Cohesion": [10.0, 20.0],
        }
    ).to_csv(shb_csv, index=False)

    res = GeoDataCombiner.combine_geo_spt_shearbox(spt_csv, shb_csv, out_csv)
    assert len(res) == 1
    assert res.iloc[0]["SAMP_TOP"] == 2.5
    assert out_csv.exists()


def test_combine_cpt_spt_sorted_and_nan_safe(tmp_path: Path) -> None:
    spt_csv = tmp_path / "spt.csv"
    cpt_csv = tmp_path / "cpt.csv"
    out_csv = tmp_path / "cpt_spt.csv"

    # Unsorted coordinates to verify sorting doesn't break positional alignment
    pd.DataFrame(
        {
            "BH_Type": ["B", "B"],
            "Report No.": ["R1", "R1"],
            "Hole ID": ["H2", "H1"],
            "Easting_x": [830500.0, 830000.0],
            "Northing_x": [820500.0, 820000.0],
            "TopElev_y": [-1.0, -2.0],
            "BotElev_y": [-4.0, -5.0],
        }
    ).to_csv(spt_csv, index=False)
    pd.DataFrame(
        {
            "Easting": [830510.0, 830010.0, 830010.0],
            "Northing": [820510.0, 820010.0, 820010.0],
            "ElevCPT": [-2.0, -3.0, -4.0],
            "Qc": [12.0, 4.0, 6.0],
        }
    ).to_csv(cpt_csv, index=False)

    res = GeoDataCombiner.combine_cpt_spt(spt_csv, cpt_csv, output_csv=out_csv)
    assert len(res) == 2
    assert out_csv.exists()
    row_h1 = res[res["Easting_x"] == 830000.0].iloc[0]
    row_h2 = res[res["Easting_x"] == 830500.0].iloc[0]
    assert np.isclose(row_h1["qc"], 5.0)
    assert np.isclose(row_h2["qc"], 12.0)


def test_separate_cpt_sheets_creates_excel(tmp_path: Path) -> None:
    csv_path = tmp_path / "cpt.csv"
    pd.DataFrame(
        {
            "Check": [1, 0, 1, 0],
            "STCN_FRES": [1.2, np.nan, 3.4, 5.6],
        }
    ).to_csv(csv_path, index=False)

    prefix = str(tmp_path / "out_CPT_")
    files = GeoDataSeparator.separate_cpt_sheets(csv_path, output_prefix=prefix, group_size=5)
    assert len(files) == 1
    assert Path(files[0]).exists()
    sheets = pd.read_excel(files[0], sheet_name=None)
    assert set(sheets.keys()) == {"Sheet_name_0", "Sheet_name_1"}
    assert len(sheets["Sheet_name_0"]) == 1
    assert len(sheets["Sheet_name_1"]) == 2


def test_remove_land_functions_and_int8_fill_value(tmp_path: Path) -> None:
    in_nc = tmp_path / "in.nc"
    with nc.Dataset(in_nc, "w", format="NETCDF4") as ds:
        ds.createDimension("z", 2)
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        ds.createVariable("x", np.float32, ("x",))[:] = [820000.0, 880000.0]
        ds.createVariable("y", np.float32, ("y",))[:] = [830000.0, 840000.0]
        ds.createVariable("z", np.float32, ("z",))[:] = [-1.0, -2.0]
        lito = ds.createVariable("Lithology", "i4", ("z", "y", "x"), fill_value=-9999)
        lito[:, :, :] = 3

    sb_tif = tmp_path / "seabed.tif"
    sz_tif = tmp_path / "shenzhen.tif"
    transform = from_origin(800000.0, 860000.0, 20000.0, 20000.0)
    sb_arr = np.array([[-10.0, -10.0, -10.0], [-3.4e38, -10.0, -10.0]], dtype=np.float32)
    sz_arr = np.array([[1.0, 1.0, 1.0], [-3.4e38, -3.4e38, -3.4e38]], dtype=np.float32)
    for p, arr in ((sb_tif, sb_arr), (sz_tif, sz_arr)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=arr.shape[0],
            width=arr.shape[1],
            count=1,
            dtype="float32",
            transform=transform,
        ) as dst:
            dst.write(arr, 1)

    out1 = tmp_path / "no_land.nc"
    out2 = tmp_path / "no_sz.nc"
    out3 = tmp_path / "hide_land.nc"
    with nc.Dataset(in_nc) as var, rasterio.open(sb_tif) as sb, rasterio.open(sz_tif) as sz:
        model_land_no_(var, sb, sz, output_nc=out1)
        model_land_no_SZ(var, sb, output_nc=out2)

    with nc.Dataset(out2) as var2:
        # Out-of-HK x=880000 gets code 13
        assert (var2["Lithology"][:, :, 1] == 13).all()
        model_hide_land(var2, output_nc=out3)

    with nc.Dataset(out3) as var3:
        hidden = var3["Lithology"][:]
        assert np.ma.is_masked(hidden[:, :, 1])
        assert var3["Lithology"].dtype == np.int8


def test_predicted_soil_along_spt(tmp_path: Path) -> None:
    nc_path = tmp_path / "model.nc"
    with nc.Dataset(nc_path, "w", format="NETCDF4") as ds:
        ds.createDimension("z", 3)
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        ds.createVariable("x", np.float32, ("x",))[:] = [100.0, 200.0]
        ds.createVariable("y", np.float32, ("y",))[:] = [300.0, 400.0]
        ds.createVariable("z", np.float32, ("z",))[:] = [-1.0, -2.0, -3.0]
        lito = ds.createVariable("Lithology", "i4", ("z", "y", "x"), fill_value=-9999)
        lito[:, :, :] = 4

    csv_path = tmp_path / "spt.csv"
    pd.DataFrame(
        {
            "Rep_BH_ID": ["BH1", "BH1"],
            "TopElev": [-1.0, -2.0],
            "BotElev": [-2.0, -3.0],
            "MidElev": [-1.5, -2.5],
            "SPTN": [10, 25],
            "Easting": [105.0, 105.0],
            "Northing": [305.0, 305.0],
        }
    ).to_csv(csv_path, index=False)

    out_csv = tmp_path / "nested" / "pred.csv"
    res = predicted_soil_along_spt(nc_path, csv_path, out_csv)
    assert out_csv.exists()
    assert len(res) == 3
    assert (res["Legend Code"] == 4).all()


def test_geo_profile_visualizer(tmp_path: Path) -> None:
    bh_csv = tmp_path / "bh_vis.csv"
    pd.DataFrame(
        {
            "Location ID": ["BH1", "BH1", "BAD/ID"],
            "Depth Top": [0.0, 2.0, 0.0],
            "Depth Base": [2.0, 5.0, 1.0],
            "Legend Code": [0, 3, 1],
            "Geology Code 2": ["N/A", "Marine deposit", "Fill"],
        }
    ).to_csv(bh_csv, index=False)

    bh_dir = tmp_path / "bh_plots"
    bh_files = GeoProfileVisualizer.plot_all_borehole_profiles(bh_csv, bh_dir)
    assert len(bh_files) == 1
    assert bh_files[0].exists()

    spt_csv = tmp_path / "spt_vis.csv"
    pd.DataFrame(
        {
            "Location ID": ["BH1", "BH1", "BH_SINGLE"],
            "Depth": [1.0, 3.0, 1.0],
            "N2": [10.0, 25.0, 5.0],
        }
    ).to_csv(spt_csv, index=False)

    spt_dir = tmp_path / "spt_plots"
    spt_files = GeoProfileVisualizer.plot_all_spt_profiles(spt_csv, spt_dir)
    assert len(spt_files) == 1
    assert spt_files[0].exists()
