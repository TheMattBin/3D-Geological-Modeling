"""3D Indicator Kriging for geological lithology probability estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Default parameters
EXCEL_FILE = "CentralWater_20211230.csv"
SOFH = 100.0
SOFV = 0.0001
NUM_LAYERS = 12


def CorrFun(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    SOFH: float,
    SOFV: float,
) -> np.ndarray:
    """Anisotropic 3D exponential spatial correlation function."""
    return np.exp(-2.0 * np.sqrt(dx**2 + dy**2) / SOFH - 2.0 * dz / SOFV)


def assign_indicator_probabilities(df: pd.DataFrame, num_layers: int) -> pd.DataFrame:
    """Assign binary indicator columns ``P(I=0)..P(I=num_layers-1)`` from ``Legend Code``."""
    out = df.copy()
    for i in range(num_layers):
        col = f"P(I={i})"
        out[col] = (out["Legend Code"] == i).astype(int)
    return out


def get_indicator_matrix(df: pd.DataFrame, num_layers: int) -> np.ndarray:
    """Extract indicator columns as a dense float NumPy matrix, filling NaNs with 0."""
    indicator_cols = [f"P(I={i})" for i in range(num_layers)]
    return df[indicator_cols].fillna(0).to_numpy(dtype=float)


def indicator_kriging_3d(
    df: pd.DataFrame,
    num_layers: int = NUM_LAYERS,
    sofh: float = SOFH,
    sofv: float = SOFV,
    nx: int = 20,
    ny: int = 20,
    nz: int = 10,
    nugget: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 3D simple indicator kriging on borehole observations.

    Returns:
        Tuple ``(x, y, z, predict)`` where ``predict`` has shape
        ``(nz, ny, nx, num_layers)`` with estimated indicator probabilities.
    """
    ind_df = assign_indicator_probabilities(df, num_layers)
    indicator_cols = [f"P(I={i})" for i in range(num_layers)]
    prob_mean = ind_df[indicator_cols].mean(axis=0).to_numpy(dtype=float)

    ind_matrix = get_indicator_matrix(ind_df, num_layers) - prob_mean

    coords = ind_df[["Easting", "Northing", "ElevMid"]].to_numpy(dtype=float)
    x_known = coords[:, 0]
    y_known = coords[:, 1]
    z_known = coords[:, 2]

    # Correlation matrix among known observations
    dx = np.abs(x_known[:, None] - x_known[None, :])
    dy = np.abs(y_known[:, None] - y_known[None, :])
    dz = np.abs(z_known[:, None] - z_known[None, :])
    r_kk = CorrFun(dx, dy, dz, sofh, sofv)
    if nugget > 0:
        r_kk = r_kk + np.eye(r_kk.shape[0]) * nugget

    # Target 3D grid
    x = np.linspace(x_known.min() - 1.0, x_known.max() + 1.0, nx)
    y = np.linspace(y_known.min() - 1.0, y_known.max() + 1.0, ny)
    z = np.linspace(z_known.max() + 1.0, z_known.min() - 1.0, nz)
    zu, yu, xu = np.meshgrid(z, y, x, indexing="ij")

    # Correlation between unknown grid nodes and known observations
    dxu = np.abs(xu.ravel()[:, None] - x_known[None, :])
    dyu = np.abs(yu.ravel()[:, None] - y_known[None, :])
    dzu = np.abs(zu.ravel()[:, None] - z_known[None, :])
    r_uk = CorrFun(dxu, dyu, dzu, sofh, sofv)

    # Solve R_kk * W = I instead of explicitly inverting R_kk
    try:
        weights = np.linalg.solve(r_kk, ind_matrix)
    except np.linalg.LinAlgError:
        weights, _, _, _ = np.linalg.lstsq(r_kk, ind_matrix, rcond=None)

    predict = (r_uk @ weights + prob_mean).reshape(nz, ny, nx, num_layers)
    return x, y, z, predict


def main() -> None:
    df = pd.read_csv(EXCEL_FILE)
    indicator_kriging_3d(df, num_layers=NUM_LAYERS, sofh=SOFH, sofv=SOFV)


if __name__ == "__main__":
    main()
