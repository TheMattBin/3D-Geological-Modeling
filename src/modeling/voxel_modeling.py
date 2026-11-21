"""3D Geological/Geotechnical Voxel Modeling using Machine Learning.

Fits spatial classifiers to borehole lithology point clouds, predicts lithology
classes and Shannon information entropy over a 3D voxel grid, optionally masks
cells above seabed elevation, and exports results to NetCDF4.
"""

from __future__ import annotations

import os
from typing import Any

import netCDF4
import numpy as np
import numpy.ma as ma
import pandas as pd
import rasterio
from scipy.stats import entropy
from sklearn import neighbors, svm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.neural_network import MLPClassifier

ESRI_HK1980_PE_STRING = (
    'PROJCS["Hong_Kong_1980_Grid",GEOGCS["GCS_Hong_Kong_1980",'
    'DATUM["D_Hong_Kong_1980",SPHEROID["International_1924",6378388.0,297.0]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",836694.05],PARAMETER["False_Northing",819069.8],'
    'PARAMETER["Central_Meridian",114.1785555555556],'
    'PARAMETER["Scale_Factor",1.0],PARAMETER["Latitude_Of_Origin",22.31213333333334],UNIT["Meter",1.0]],'
    'VERTCS["Hong_Kong_Principal_Datum",VDATUM["Hong_Kong_Principal_Datum"],'
    'PARAMETER["Vertical_Shift",0.0],PARAMETER["Direction",1.0],UNIT["Meter",1.0]]'
)


class BaseVoxelModel:
    """Base class for 3D geological voxel modeling."""

    def __init__(
        self,
        dist: float = 100,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 100.0,
        grid_spacing_z: float = 1.0,
        mask_land_entropy: bool = False,
    ):
        self.dist = dist
        self.grid_spacing_xy = grid_spacing_xy
        self.grid_spacing_z = grid_spacing_z
        self.mask_land_entropy = mask_land_entropy
        self.seabed_raster = rasterio.open(seabed_raster_path) if seabed_raster_path else None

    def close(self) -> None:
        """Close any open raster dataset handle."""
        if self.seabed_raster is not None:
            self.seabed_raster.close()
            self.seabed_raster = None

    def __enter__(self) -> BaseVoxelModel:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def point_cloud_trans(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Discretize borehole intervals into a 3D lithology point cloud."""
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
                mid_z = top - lito_length / 2
                lito_points.append([easting, northing, mid_z, legend_code])
                continue
            npoints = int(lito_length)
            for point in range(1, npoints + 1):
                z = top - lito_length * point / (npoints + 1)
                lito_points.append([easting, northing, z, legend_code])

        lito_np = np.asarray(lito_points, dtype=float)
        coor_trans = np.hstack((lito_np[:, :2] / self.dist, lito_np[:, 2:3]))
        soil_class = lito_np[:, 3]
        return lito_np, coor_trans, soil_class

    def _build_grid(self, coor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build 3D voxel cell centers spanning the bounding box of ``coor``."""
        x_min, x_max = coor[:, 0].min() - 1, coor[:, 0].max() + 1
        y_min, y_max = coor[:, 1].min() - 1, coor[:, 1].max() + 1
        z_min, z_max = coor[:, 2].min() - 1, coor[:, 2].max() + 1

        vertex_cols = np.arange(x_min, x_max, self.grid_spacing_xy)
        vertex_rows = np.arange(y_min, y_max, self.grid_spacing_xy)
        vertex_lays = np.arange(z_max, z_min, -self.grid_spacing_z)

        cell_cols = (vertex_cols[1:] + vertex_cols[:-1]) / 2
        cell_rows = (vertex_rows[1:] + vertex_rows[:-1]) / 2
        cell_lays = (vertex_lays[1:] + vertex_lays[:-1]) / 2

        if cell_cols.size == 0 or cell_rows.size == 0 or cell_lays.size == 0:
            raise ValueError(
                "Voxel grid has zero cells along at least one axis "
                f"(shape=({cell_lays.size}, {cell_rows.size}, {cell_cols.size})). "
                "Decrease grid_spacing_xy / grid_spacing_z to fit the data extent."
            )
        return cell_cols, cell_rows, cell_lays

    def _grid_queries(
        self, cell_cols: np.ndarray, cell_rows: np.ndarray, cell_lays: np.ndarray
    ) -> np.ndarray:
        """Transformed query coordinates for every voxel in (lay, row, col) order."""
        n_lays = cell_lays.shape[0]
        n_rows = cell_rows.shape[0]
        n_cols = cell_cols.shape[0]
        xq = np.empty((n_lays, n_rows, n_cols, 3))
        xq[..., 0] = (cell_cols / self.dist)[None, None, :]
        xq[..., 1] = (cell_rows / self.dist)[None, :, None]
        xq[..., 2] = cell_lays[:, None, None]
        return xq.reshape(-1, 3)

    def _predict_grid(
        self, clf: Any, cell_cols: np.ndarray, cell_rows: np.ndarray, cell_lays: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run batched predictions and base-2 Shannon entropy over the voxel grid."""
        shape = (cell_lays.shape[0], cell_rows.shape[0], cell_cols.shape[0])
        xq = self._grid_queries(cell_cols, cell_rows, cell_lays)
        lito = clf.predict(xq).reshape(shape)
        ent = entropy(clf.predict_proba(xq), base=2, axis=1).reshape(shape)
        return lito, ent

    def _seabed_masks(
        self, cell_cols: np.ndarray, cell_rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Seabed elevation and nodata-land mask per (row, col)."""
        assert self.seabed_raster is not None
        seabed = self.seabed_raster.read(1)
        n_rows = cell_rows.shape[0]
        n_cols = cell_cols.shape[0]
        val = np.empty((n_rows, n_cols), dtype=seabed.dtype)
        land = np.zeros((n_rows, n_cols), dtype=bool)
        for row in range(n_rows):
            for col in range(n_cols):
                r, c = self.seabed_raster.index(cell_cols[col], cell_rows[row])
                v = seabed[r, c]
                val[row, col] = v
                land[row, col] = v <= -3.4e38
        return val, land

    def _apply_seabed_mask(
        self,
        cell_cols: np.ndarray,
        cell_rows: np.ndarray,
        cell_lays: np.ndarray,
        lito_matrix: ma.MaskedArray,
        prob_matrix: ma.MaskedArray,
    ) -> None:
        """Apply seabed water/land masking in place when a seabed raster is configured."""
        if self.seabed_raster is None:
            return
        val, land = self._seabed_masks(cell_cols, cell_rows)
        if self.mask_land_entropy:
            prob_matrix[np.broadcast_to(land[None, :, :], prob_matrix.shape)] = ma.masked
        water = (~land)[None, :, :] & (cell_lays[:, None, None] >= val[None, :, :])
        lito_matrix[water] = 0
        prob_matrix[water] = ma.masked

    def _fit_predict_with_clf(
        self,
        clf: Any,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        """Fit ``clf`` and predict lithology and entropy across the voxel grid."""
        clf.fit(coor_trans, soil_class)
        cell_cols, cell_rows, cell_lays = self._build_grid(coor)
        lito, ent = self._predict_grid(clf, cell_cols, cell_rows, cell_lays)
        lito_matrix = ma.array(lito, copy=True)
        prob_matrix = ma.array(ent, copy=True)
        self._apply_seabed_mask(cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix)
        return cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix

    def create_voxel(
        self,
        cell_cols: np.ndarray,
        cell_rows: np.ndarray,
        cell_lays: np.ndarray,
        lito_matrix: np.ndarray | ma.MaskedArray,
        prob_matrix: np.ndarray | ma.MaskedArray,
        filename: str | os.PathLike[str],
    ) -> None:
        """Export 3D lithology and entropy grids to a NetCDF4 file."""
        n_cols = cell_cols.shape[0]
        n_rows = cell_rows.shape[0]
        n_lays = cell_lays.shape[0]
        with netCDF4.Dataset(filename, "w", format="NETCDF4") as out_ds:
            out_ds.createDimension("z", n_lays)
            out_ds.createDimension("y", n_rows)
            out_ds.createDimension("x", n_cols)
            nc_z = out_ds.createVariable("z", np.float32, ("z",))
            nc_y = out_ds.createVariable("y", np.float32, ("y",))
            nc_x = out_ds.createVariable("x", np.float32, ("x",))
            nc_lithology = out_ds.createVariable(
                "Lithology", "i4", ("z", "y", "x"), fill_value=-9999
            )
            nc_entropy = out_ds.createVariable(
                "Information Entropy", np.float32, ("z", "y", "x"), fill_value=-9999
            )
            nc_x[:] = cell_cols
            nc_y[:] = cell_rows
            nc_z[:] = cell_lays
            nc_lithology[:, :, :] = lito_matrix
            nc_entropy[:, :, :] = prob_matrix
            nc_lithology.long_name = "Lithology"
            nc_entropy.long_name = "Entropy"
            nc_z.positive = "up"
            nc_y.standard_name = "projection_y_coordinate"
            nc_y.units = "m"
            nc_x.standard_name = "projection_x_coordinate"
            nc_x.units = "m"
            out_ds.esri_pe_string = ESRI_HK1980_PE_STRING

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        raise NotImplementedError

    def run(self, df: pd.DataFrame, filename: str | os.PathLike[str], **kwargs: Any) -> None:
        """Run end-to-end point-cloud conversion, modeling, and NetCDF export."""
        lito_np, coor_trans, soil_class = self.point_cloud_trans(df)
        cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix = self.fit_predict(
            lito_np, coor_trans, soil_class, **kwargs
        )
        self.create_voxel(cell_cols, cell_rows, cell_lays, lito_matrix, prob_matrix, filename)


class KNNVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        n_neighbors: int = 15,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 100.0,
        grid_spacing_z: float = 1.0,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
        )
        self.n_neighbors = n_neighbors

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        clf = neighbors.KNeighborsClassifier(self.n_neighbors, weights="distance")
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


class RFVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        n_estimators: int = 45,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 10.0,
        grid_spacing_z: float = 0.2,
        random_state: int | None = None,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
        )
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        clf = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state)
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


class SVMVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        gamma: float = 0.5,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 10.0,
        grid_spacing_z: float = 0.2,
        random_state: int | None = None,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
        )
        self.gamma = gamma
        self.random_state = random_state

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        base_svc = svm.SVC(kernel="rbf", gamma=self.gamma, random_state=self.random_state)
        clf = CalibratedClassifierCV(base_svc, ensemble=False)
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


class GBCVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        n_estimators: int = 400,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 50.0,
        grid_spacing_z: float = 1.0,
        random_state: int | None = None,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
            mask_land_entropy=True,
        )
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        clf = GradientBoostingClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state
        )
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


class NNVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        alpha: float = 0.01,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 1000.0,
        grid_spacing_z: float = 1.0,
        random_state: int | None = None,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
        )
        self.alpha = alpha
        self.random_state = random_state

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        clf = MLPClassifier(
            activation="logistic",
            solver="adam",
            hidden_layer_sizes=(25, 25, 25),
            max_iter=10000,
            alpha=self.alpha,
            random_state=self.random_state,
        )
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


class StackedVoxelModel(BaseVoxelModel):
    def __init__(
        self,
        dist: float = 100,
        seabed_raster_path: str | os.PathLike[str] | None = None,
        grid_spacing_xy: float = 1000.0,
        grid_spacing_z: float = 1.0,
        random_state: int | None = None,
    ):
        super().__init__(
            dist=dist,
            seabed_raster_path=seabed_raster_path,
            grid_spacing_xy=grid_spacing_xy,
            grid_spacing_z=grid_spacing_z,
        )
        self.random_state = random_state

    def fit_predict(
        self,
        coor: np.ndarray,
        coor_trans: np.ndarray,
        soil_class: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ma.MaskedArray, ma.MaskedArray]:
        estimators = [
            ("knn", neighbors.KNeighborsClassifier(15, weights="distance")),
            ("rf", RandomForestClassifier(n_estimators=80, random_state=self.random_state)),
        ]
        clf = StackingClassifier(estimators=estimators)
        return self._fit_predict_with_clf(clf, coor, coor_trans, soil_class)


# Example CLI usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Unified 3D Geological Voxel Modeling")
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--out", required=True, help="Output NetCDF file")
    parser.add_argument(
        "--method",
        required=True,
        choices=["knn", "rf", "svm", "gbc", "nn", "stacked"],
        help="Modeling method",
    )
    parser.add_argument("--dist", type=float, default=100, help="Distance scaling factor")
    parser.add_argument(
        "--n_estimators", type=int, default=100, help="Number of estimators (RF/GBC)"
    )
    parser.add_argument("--gamma", type=float, default=0.5, help="Gamma for SVM")
    parser.add_argument("--alpha", type=float, default=0.01, help="Alpha for NN")
    parser.add_argument("--n_neighbors", type=int, default=15, help="Number of neighbors (KNN)")
    parser.add_argument("--seabed", type=str, default=None, help="Seabed raster path")
    parser.add_argument(
        "--grid-xy", type=float, default=None, help="Optional horizontal grid spacing (m)"
    )
    parser.add_argument(
        "--grid-z", type=float, default=None, help="Optional vertical grid spacing (m)"
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    grid_kwargs: dict[str, Any] = {}
    if args.grid_xy is not None:
        grid_kwargs["grid_spacing_xy"] = args.grid_xy
    if args.grid_z is not None:
        grid_kwargs["grid_spacing_z"] = args.grid_z

    model: BaseVoxelModel
    if args.method == "knn":
        model = KNNVoxelModel(
            dist=args.dist,
            n_neighbors=args.n_neighbors,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )
    elif args.method == "rf":
        model = RFVoxelModel(
            dist=args.dist,
            n_estimators=args.n_estimators,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )
    elif args.method == "svm":
        model = SVMVoxelModel(
            dist=args.dist,
            gamma=args.gamma,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )
    elif args.method == "gbc":
        model = GBCVoxelModel(
            dist=args.dist,
            n_estimators=args.n_estimators,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )
    elif args.method == "nn":
        model = NNVoxelModel(
            dist=args.dist,
            alpha=args.alpha,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )
    else:
        model = StackedVoxelModel(
            dist=args.dist,
            seabed_raster_path=args.seabed,
            **grid_kwargs,
        )

    with model:
        model.run(df, args.out)
