"""Utilities for masking land and out-of-domain regions in 3D lithology NetCDF models."""

from __future__ import annotations

import os

import netCDF4 as nc
import numpy as np
import numpy.ma as ma
import rasterio

from src.modeling.voxel_modeling import ESRI_HK1980_PE_STRING


def load_nc_dataset(nc_path: str | os.PathLike[str]) -> nc.Dataset:
    """Load a NetCDF dataset from the given path."""
    return nc.Dataset(nc_path)


def load_raster(raster_path: str | os.PathLike[str]) -> rasterio.io.DatasetReader:
    """Load a raster file from the given path."""
    return rasterio.open(raster_path)


def model_land_no_(
    var: nc.Dataset,
    seabed_raster: rasterio.io.DatasetReader,
    shenzhen_raster: rasterio.io.DatasetReader,
    output_nc: str | os.PathLike[str] = "removeland.nc",
) -> None:
    """Mask land and Shenzhen area (code 12) in lithology NetCDF and save to a new file."""
    lito_matrix = var["Lithology"][:]
    x_coords = var["x"][:]
    y_coords = var["y"][:]
    z_coords = var["z"][:]
    north = lito_matrix.shape[1]
    east = lito_matrix.shape[2]

    sz_band = shenzhen_raster.read(1)
    sb_band = seabed_raster.read(1)
    land = np.zeros((north, east), dtype=bool)
    for j in range(north):
        for i in range(east):
            if (
                800576.1164593603 <= x_coords[i] <= 870476.1164593603
                and 834121.0385106392 <= y_coords[j] <= 858521.0385106392
            ):
                r, c = shenzhen_raster.index(x_coords[i], y_coords[j])
                if sz_band[r, c] > -3.4e38:
                    land[j, i] = True
            if 801975.0 <= x_coords[i] <= 860025.0 and 800975.0 <= y_coords[j] <= 847525.0:
                r, c = seabed_raster.index(x_coords[i], y_coords[j])
                if sb_band[r, c] <= -3.4e38:
                    land[j, i] = True
    lito_matrix[:, land] = 12
    _write_lithology_nc(output_nc, lito_matrix, x_coords, y_coords, z_coords)


def model_land_no_SZ(
    var: nc.Dataset,
    seabed_raster: rasterio.io.DatasetReader,
    output_nc: str | os.PathLike[str] = "removeland_noZHv2.nc",
) -> None:
    """Mask land (code 12) and out-of-HK area (code 13) in lithology NetCDF."""
    lito_matrix = var["Lithology"][:]
    x_coords = var["x"][:]
    y_coords = var["y"][:]
    z_coords = var["z"][:]
    north = lito_matrix.shape[1]
    east = lito_matrix.shape[2]

    sb_band = seabed_raster.read(1)
    land = np.zeros((north, east), dtype=bool)
    out_hk = np.zeros((north, east), dtype=bool)
    for j in range(north):
        for i in range(east):
            if 801975.0 <= x_coords[i] <= 860025.0 and 800975.0 <= y_coords[j] <= 847525.0:
                r, c = seabed_raster.index(x_coords[i], y_coords[j])
                if sb_band[r, c] <= -3.4e38:
                    land[j, i] = True
            else:
                out_hk[j, i] = True
    lito_matrix[:, land] = 12
    lito_matrix[:, out_hk] = 13
    _write_lithology_nc(
        output_nc, lito_matrix, x_coords, y_coords, z_coords, add_esri_pe_string=True
    )


def model_hide_land(
    var: nc.Dataset,
    output_nc: str | os.PathLike[str] = "removeland_hide_all_land.nc",
) -> None:
    """Hide land (code 12) and out-of-HK (code 13) voxels by masking them in NetCDF output."""
    lito_matrix = var["Lithology"][:]
    x_coords = var["x"][:]
    y_coords = var["y"][:]
    z_coords = var["z"][:]
    masked = ma.masked_where((lito_matrix == 12) | (lito_matrix == 13), lito_matrix)
    _write_lithology_nc(
        output_nc, masked, x_coords, y_coords, z_coords, dtype="i1", add_esri_pe_string=True
    )


def _write_lithology_nc(
    output_nc: str | os.PathLike[str],
    lito_matrix: np.ndarray | ma.MaskedArray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    z_coords: np.ndarray,
    ref_var: nc.Dataset | None = None,
    dtype: str = "i4",
    add_esri_pe_string: bool = False,
) -> None:
    """Write a 3D lithology array to a NetCDF4 file."""
    _ = ref_var  # Kept optional for backwards compatibility; caller owns its input dataset
    fill_value = -128 if dtype == "i1" else -9999
    with nc.Dataset(output_nc, "w", format="NETCDF4") as out_ds:
        out_ds.createDimension("z", len(z_coords))
        out_ds.createDimension("y", len(y_coords))
        out_ds.createDimension("x", len(x_coords))
        nc_z = out_ds.createVariable("z", np.float32, ("z",))
        nc_y = out_ds.createVariable("y", np.float32, ("y",))
        nc_x = out_ds.createVariable("x", np.float32, ("x",))
        nc_lithology = out_ds.createVariable(
            "Lithology", dtype, ("z", "y", "x"), fill_value=fill_value
        )
        nc_x[:] = x_coords
        nc_y[:] = y_coords
        nc_z[:] = z_coords
        nc_lithology[:, :, :] = lito_matrix
        nc_lithology.long_name = "Lithology"
        nc_z.positive = "down"
        nc_y.standard_name = "projection_y_coordinate"
        nc_y.units = "m"
        nc_x.standard_name = "projection_x_coordinate"
        nc_x.units = "m"
        if add_esri_pe_string:
            out_ds.esri_pe_string = ESRI_HK1980_PE_STRING


def main() -> None:
    # Example usage; update the paths as needed
    nc_path = "./data/removeland_noZHv2.nc"
    with load_nc_dataset(nc_path) as var:
        model_hide_land(var, output_nc="removeland_hide_all_land.nc")


if __name__ == "__main__":
    main()
