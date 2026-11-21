"""Example 3D geological voxel modeling workflow for Hong Kong offshore boreholes."""

from __future__ import annotations

import netCDF4
import numpy as np
import numpy.ma as ma
import pandas as pd
import rasterio
from scipy.stats import entropy
from sklearn import neighbors
from sklearn.metrics import confusion_matrix

from src.modeling.voxel_modeling import ESRI_HK1980_PE_STRING

# --- Constants and file paths ---
HK_MODEL_PATH = "HK_BH_model.csv"
SEABED_RASTER_PATH = "seabed_no_hk.tif"
SHENZHEN_RASTER_PATH = "ShenzhenArea_PolygonToRaster1.tif"
VOXEL_DIST = 100
N_NEIGHBORS = 15


def voxel_model(
    df: pd.DataFrame,
    dist: float,
    seabed_raster_path: str = SEABED_RASTER_PATH,
    shenzhen_raster_path: str = SHENZHEN_RASTER_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
    # Build lithology point cloud
    lito_points: list[list[float]] = []
    for easting, northing, gl, depth_top, depth_base, legend_code in zip(
        df["Easting"],
        df["Northing"],
        df["Ground Level"],
        df["Depth Top"],
        df["Depth Base"],
        df["Legend Code"],
        strict=True,
    ):
        top = gl - depth_top
        base = gl - depth_base
        lito_points.append([easting, northing, top, legend_code])
        lito_points.append([easting, northing, base, legend_code])
        lito_length = top - base
        if lito_length < 1:
            lito_points.append([easting, northing, top - lito_length / 2, legend_code])
        else:
            npoints = int(lito_length)
            for point in range(1, npoints + 1):
                z = top - lito_length * point / (npoints + 1)
                lito_points.append([easting, northing, z, legend_code])

    lito_np = np.asarray(lito_points, dtype=float)
    coor_trans = np.hstack((lito_np[:, :2] / dist, lito_np[:, 2:3]))
    soil_class = lito_np[:, 3]

    # Fit kNN classifier
    clf = neighbors.KNeighborsClassifier(N_NEIGHBORS, weights="distance")
    clf.fit(coor_trans, soil_class)

    # Define voxel grid
    x_min, x_max = lito_np[:, 0].min() - 1, lito_np[:, 0].max() + 1
    y_min, y_max = lito_np[:, 1].min() - 1, lito_np[:, 1].max() + 1
    z_min, z_max = lito_np[:, 2].min() - 1, lito_np[:, 2].max() + 1
    vertex_cols = np.arange(x_min, x_max, 500)
    vertex_rows = np.arange(y_min, y_max, 500)
    vertex_lays = np.arange(z_max, z_min, -1)
    cell_cols = (vertex_cols[1:] + vertex_cols[:-1]) / 2
    cell_rows = (vertex_rows[1:] + vertex_rows[:-1]) / 2
    cell_lays = (vertex_lays[1:] + vertex_lays[:-1]) / 2
    n_cols, n_rows, n_lays = cell_cols.shape[0], cell_rows.shape[0], cell_lays.shape[0]

    # Batched voxel predictions
    xq = np.empty((n_lays, n_rows, n_cols, 3))
    xq[..., 0] = (cell_cols / dist)[None, None, :]
    xq[..., 1] = (cell_rows / dist)[None, :, None]
    xq[..., 2] = cell_lays[:, None, None]
    lito_matrix = ma.array(clf.predict(xq.reshape(-1, 3)).reshape(n_lays, n_rows, n_cols))
    prob_matrix = ma.array(
        entropy(clf.predict_proba(xq.reshape(-1, 3)), base=2, axis=1).reshape(
            n_lays, n_rows, n_cols
        )
    )

    # Seabed / Shenzhen masking using context managers to avoid leaking handles
    in_sz = np.zeros((n_rows, n_cols), dtype=bool)
    sb_val = np.full((n_rows, n_cols), np.nan)
    sb_has = np.zeros((n_rows, n_cols), dtype=bool)
    sb_nodata_2d = np.zeros((n_rows, n_cols), dtype=bool)

    with (
        rasterio.open(seabed_raster_path) as seabed_raster,
        rasterio.open(shenzhen_raster_path) as shenzhen_raster,
    ):
        sz_band = shenzhen_raster.read(1)
        sb_band = seabed_raster.read(1)

        for row in range(n_rows):
            for col in range(n_cols):
                cc, cr = cell_cols[col], cell_rows[row]
                if (
                    800576.1164593603 <= cc <= 870476.1164593603
                    and 834121.0385106392 <= cr <= 858521.0385106392
                ):
                    try:
                        x_sz, y_sz = shenzhen_raster.index(cc, cr)
                        if sz_band[x_sz, y_sz] > -3.4e38:
                            in_sz[row, col] = True
                    except IndexError:
                        pass
                if 801975.0 <= cc <= 860025.0 and 800975.0 <= cr <= 847525.0:
                    try:
                        r_sb, c_sb = seabed_raster.index(cc, cr)
                        sb_val[row, col] = sb_band[r_sb, c_sb]
                        sb_has[row, col] = True
                        if sb_band[r_sb, c_sb] <= -3.4e38:
                            sb_nodata_2d[row, col] = True
                    except IndexError:
                        pass

    prob_matrix[np.broadcast_to(sb_nodata_2d[None, :, :], prob_matrix.shape)] = ma.masked
    water = sb_has & ~sb_nodata_2d & ~in_sz & (cell_lays[:, None, None] >= sb_val[None, :, :])
    lito_matrix[water] = 0
    prob_matrix[water] = ma.masked

    # Confusion matrix (for reporting, not used further)
    predicted = clf.predict(coor_trans)
    _ = confusion_matrix(soil_class, predicted)

    return cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix


def createVoxel(
    cell_cols: np.ndarray,
    cell_rows: np.ndarray,
    cell_lays: np.ndarray,
    lito_matrix: np.ndarray | ma.MaskedArray,
    prob_matrix: np.ndarray | ma.MaskedArray,
    dist: float,
    output_path: str | None = None,
) -> None:
    n_cols, n_rows, n_lays = cell_cols.shape[0], cell_rows.shape[0], cell_lays.shape[0]
    filename = output_path or f"kNN_airport_250x250x2_{dist} distance.nc"
    with netCDF4.Dataset(filename, "w", format="NETCDF4") as out_ds:
        out_ds.createDimension("z", n_lays)
        out_ds.createDimension("y", n_rows)
        out_ds.createDimension("x", n_cols)
        nc_z = out_ds.createVariable("z", np.float32, ("z",))
        nc_y = out_ds.createVariable("y", np.float32, ("y",))
        nc_x = out_ds.createVariable("x", np.float32, ("x",))
        nc_lithology = out_ds.createVariable("Lithology", "i1", ("z", "y", "x"), fill_value=-128)
        info_entro = out_ds.createVariable(
            "Information Entropy", np.float32, ("z", "y", "x"), fill_value=-9999
        )
        nc_x[:] = cell_cols
        nc_y[:] = cell_rows
        nc_z[:] = cell_lays
        nc_lithology[:, :, :] = lito_matrix
        info_entro[:, :, :] = prob_matrix
        nc_lithology.long_name = "Lithology"
        info_entro.long_name = "Entropy"
        nc_z.positive = "up"
        nc_y.standard_name = "projection_y_coordinate"
        nc_y.units = "m"
        nc_x.standard_name = "projection_x_coordinate"
        nc_x.units = "m"
        out_ds.esri_pe_string = ESRI_HK1980_PE_STRING


def main() -> None:
    df_hk = pd.read_csv(HK_MODEL_PATH)
    cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix = voxel_model(df_hk, VOXEL_DIST)
    createVoxel(cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix, VOXEL_DIST)


if __name__ == "__main__":
    main()
