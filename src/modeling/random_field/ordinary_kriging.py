"""3D Ordinary Kriging for geotechnical properties (e.g., SPT-N)."""

from __future__ import annotations

import os
from datetime import datetime

import netCDF4
import numpy as np
import pandas as pd
from pykrige.ok3d import OrdinaryKriging3D


def create_netcdf(
    filename: str | os.PathLike[str],
    vertex_cols: np.ndarray,
    vertex_rows: np.ndarray,
    vertex_lays: np.ndarray,
    data: np.ndarray,
) -> None:
    """Write a 3D SPT-N kriging grid to a NetCDF4 file."""
    n_cols = vertex_cols.shape[0]
    n_rows = vertex_rows.shape[0]
    n_lays = vertex_lays.shape[0]
    with netCDF4.Dataset(filename, "w", format="NETCDF4") as out_ds:
        out_ds.createDimension("z", n_lays)
        out_ds.createDimension("y", n_rows)
        out_ds.createDimension("x", n_cols)
        nc_z = out_ds.createVariable("z", np.float32, ("z",))
        nc_y = out_ds.createVariable("y", np.float32, ("y",))
        nc_x = out_ds.createVariable("x", np.float32, ("x",))
        nc_spt = out_ds.createVariable("SPT-N", np.float32, ("z", "y", "x"), fill_value=-9999)
        nc_x[:] = vertex_cols
        nc_y[:] = vertex_rows
        nc_z[:] = vertex_lays
        nc_spt[:, :, :] = data
        nc_spt.long_name = "SPT-N"
        nc_z.positive = "up"
        nc_y.standard_name = "projection_y_coordinate"
        nc_y.units = "m"
        nc_x.standard_name = "projection_x_coordinate"
        nc_x.units = "m"


def run_ordinary_kriging_3d(
    df: pd.DataFrame,
    output_nc: str | os.PathLike[str] | None = None,
    variogram_model: str = "exponential",
    grid_spacing_xy: float = 1000.0,
    grid_spacing_z: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 3D Ordinary Kriging on SPT-N borehole data and optionally save to NetCDF4."""
    coor = np.stack(
        (
            df["Easting"].to_numpy(dtype=float),
            df["Northing"].to_numpy(dtype=float),
            df["MidElev"].to_numpy(dtype=float),
        ),
        axis=-1,
    )
    spt_n = df["SPTN"].to_numpy(dtype=float)

    x_min, x_max = coor[:, 0].min() - 1.0, coor[:, 0].max() + 1.0
    y_min, y_max = coor[:, 1].min() - 1.0, coor[:, 1].max() + 1.0
    z_min, z_max = coor[:, 2].min() - 1.0, coor[:, 2].max() + 1.0

    vertex_cols = np.arange(x_min, x_max, grid_spacing_xy)
    vertex_rows = np.arange(y_min, y_max, grid_spacing_xy)
    vertex_lays = np.arange(z_max, z_min, -grid_spacing_z)

    ok3d = OrdinaryKriging3D(
        coor[:, 0], coor[:, 1], coor[:, 2], spt_n, variogram_model=variogram_model
    )
    k3d1, _ = ok3d.execute("grid", vertex_cols, vertex_rows, vertex_lays)

    if output_nc is not None:
        create_netcdf(output_nc, vertex_cols, vertex_rows, vertex_lays, k3d1)
    return vertex_cols, vertex_rows, vertex_lays, np.asarray(k3d1)


def main() -> None:
    csv_path = "SPT_CW.csv"
    df = pd.read_csv(csv_path)
    timestamp = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
    filename = f"ordinary_kriging_3d-{timestamp}.nc"
    run_ordinary_kriging_3d(df, output_nc=filename)


if __name__ == "__main__":
    main()
