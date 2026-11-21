from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from src.modeling import (
    BaseVoxelModel,
    GBCVoxelModel,
    KNNVoxelModel,
    NNVoxelModel,
    RFVoxelModel,
    StackedVoxelModel,
    SVMVoxelModel,
)


def _make_borehole_df() -> pd.DataFrame:
    rows = []
    coords = [
        (830000.0, 820000.0),
        (830100.0, 820000.0),
        (830000.0, 820100.0),
        (830100.0, 820100.0),
        (830050.0, 820050.0),
        (830150.0, 820150.0),
    ]
    for east, north in coords:
        rows.append(
            {
                "Easting": east,
                "Northing": north,
                "Ground Level": 0.0,
                "Depth Top": 0.0,
                "Depth Base": 3.0,
                "Legend Code": 1,
            }
        )
        rows.append(
            {
                "Easting": east,
                "Northing": north,
                "Ground Level": 0.0,
                "Depth Top": 3.0,
                "Depth Base": 6.0,
                "Legend Code": 2,
            }
        )
        rows.append(
            {
                "Easting": east,
                "Northing": north,
                "Ground Level": 0.0,
                "Depth Top": 6.0,
                "Depth Base": 6.5,
                "Legend Code": 3,
            }
        )
    return pd.DataFrame(rows)


def _make_seabed_tif(path: Path) -> Path:
    data = np.full((10, 10), -2.0, dtype=np.float32)
    # Mark one corner as land (nodata <= -3.4e38)
    data[0, 0] = np.float32(-3.4e38)
    transform = from_origin(829950.0, 820200.0, 25.0, 25.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        transform=transform,
    ) as dst:
        dst.write(data, 1)
    return path


def test_point_cloud_trans_thin_and_thick_layers() -> None:
    df = pd.DataFrame(
        {
            "Easting": [100.0, 100.0],
            "Northing": [200.0, 200.0],
            "Ground Level": [10.0, 10.0],
            "Depth Top": [0.0, 0.5],
            "Depth Base": [0.5, 3.5],
            "Legend Code": [1, 2],
        }
    )
    model = BaseVoxelModel(dist=50.0)
    lito_np, coor_trans, soil_class = model.point_cloud_trans(df)
    # Thin layer (0.5m): top, base, midpoint = 3 points
    # Thick layer (3.0m): top, base, 3 interior points = 5 points
    assert len(lito_np) == 8
    assert np.allclose(coor_trans[:, 0], 2.0)
    assert np.allclose(coor_trans[:, 1], 4.0)
    assert list(soil_class[:3]) == [1.0, 1.0, 1.0]
    assert list(soil_class[3:]) == [2.0, 2.0, 2.0, 2.0, 2.0]


def test_empty_grid_raises_clear_error() -> None:
    df = _make_borehole_df()
    model = KNNVoxelModel(dist=100, n_neighbors=3, grid_spacing_xy=5000.0, grid_spacing_z=1.0)
    lito_np, coor_trans, soil_class = model.point_cloud_trans(df)
    with pytest.raises(ValueError, match="zero cells"):
        model.fit_predict(lito_np, coor_trans, soil_class)


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: KNNVoxelModel(dist=100, n_neighbors=3, grid_spacing_xy=50.0, grid_spacing_z=2.0),
        lambda: RFVoxelModel(
            dist=100, n_estimators=10, grid_spacing_xy=50.0, grid_spacing_z=2.0, random_state=0
        ),
        lambda: SVMVoxelModel(
            dist=100, gamma=0.5, grid_spacing_xy=50.0, grid_spacing_z=2.0, random_state=0
        ),
        lambda: GBCVoxelModel(
            dist=100, n_estimators=10, grid_spacing_xy=50.0, grid_spacing_z=2.0, random_state=0
        ),
        lambda: NNVoxelModel(
            dist=100, alpha=0.01, grid_spacing_xy=50.0, grid_spacing_z=2.0, random_state=0
        ),
        lambda: StackedVoxelModel(
            dist=100, grid_spacing_xy=50.0, grid_spacing_z=2.0, random_state=0
        ),
    ],
)
def test_all_voxel_models_run_and_write_netcdf(model_factory, tmp_path: Path) -> None:
    df = _make_borehole_df()
    out_nc = tmp_path / "voxel.nc"
    with model_factory() as model:
        model.run(df, out_nc)

    assert out_nc.exists()
    with nc.Dataset(out_nc) as ds:
        assert set(ds.variables.keys()) == {"x", "y", "z", "Lithology", "Information Entropy"}
        lito = ds["Lithology"][:]
        ent = ds["Information Entropy"][:]
        assert lito.shape == (len(ds["z"]), len(ds["y"]), len(ds["x"]))
        assert ent.shape == lito.shape
        assert "Hong_Kong_1980_Grid" in ds.esri_pe_string


def test_seabed_masking_and_context_manager_cleanup(tmp_path: Path) -> None:
    df = _make_borehole_df()
    seabed_tif = _make_seabed_tif(tmp_path / "seabed.tif")
    out_nc = tmp_path / "masked.nc"

    model = GBCVoxelModel(
        dist=100,
        n_estimators=10,
        seabed_raster_path=seabed_tif,
        grid_spacing_xy=50.0,
        grid_spacing_z=1.0,
        random_state=0,
    )
    with model:
        assert model.seabed_raster is not None
        lito_np, coor_trans, soil_class = model.point_cloud_trans(df)
        cols, rows, lays, lito, prob = model.fit_predict(lito_np, coor_trans, soil_class)
        # Layers above seabed (-2.0m) in water cells should be lithology 0 and masked entropy
        above_seabed = lays >= -2.0
        assert above_seabed.any()
        assert (lito[above_seabed] == 0).any()
        assert np.ma.is_masked(prob)
        model.create_voxel(cols, rows, lays, lito, prob, out_nc)

    assert model.seabed_raster is None
    assert out_nc.exists()
