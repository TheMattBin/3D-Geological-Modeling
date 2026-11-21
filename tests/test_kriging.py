from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from src.modeling import indicator_kriging_3d, run_ordinary_kriging_3d
from src.modeling.random_field import CorrFun


def test_corr_fun_properties() -> None:
    assert CorrFun(np.array(0.0), np.array(0.0), np.array(0.0), 100.0, 1.0) == 1.0
    val = CorrFun(np.array(50.0), np.array(0.0), np.array(0.5), 100.0, 1.0)
    assert np.isclose(val, np.exp(-2.0))


def test_indicator_kriging_3d_shape_and_probability_sum() -> None:
    df = pd.DataFrame(
        {
            "Easting": [0.0, 50.0, 100.0, 0.0, 50.0, 100.0],
            "Northing": [0.0, 0.0, 0.0, 50.0, 50.0, 50.0],
            "ElevMid": [-1.0, -2.0, -3.0, -1.5, -2.5, -3.5],
            "Legend Code": [0, 1, 2, 0, 1, 2],
        }
    )
    x, y, z, pred = indicator_kriging_3d(df, num_layers=4, sofh=100.0, sofv=5.0, nx=5, ny=4, nz=3)
    assert x.shape == (5,)
    assert y.shape == (4,)
    assert z.shape == (3,)
    assert pred.shape == (3, 4, 5, 4)
    # Simple indicator kriging probabilities sum to 1 across mutually exclusive classes
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-5)


def test_ordinary_kriging_3d_writes_netcdf(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "Easting": rng.uniform(0, 100, 12),
            "Northing": rng.uniform(0, 100, 12),
            "MidElev": rng.uniform(-10, 0, 12),
            "SPTN": rng.uniform(5, 50, 12),
        }
    )
    out_nc = tmp_path / "spt_ok3d.nc"
    cols, rows, lays, grid = run_ordinary_kriging_3d(
        df, output_nc=out_nc, grid_spacing_xy=40.0, grid_spacing_z=4.0
    )
    assert grid.shape == (len(lays), len(rows), len(cols))
    assert out_nc.exists()
    with nc.Dataset(out_nc) as ds:
        assert "SPT-N" in ds.variables
        assert ds["SPT-N"][:].shape == grid.shape
