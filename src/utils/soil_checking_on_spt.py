"""Extract predicted soil lithology from a 3D NetCDF model along SPT borehole locations."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd


def load_nc_dataset(nc_path: str | os.PathLike[str]) -> nc.Dataset:
    """Load a NetCDF dataset from the given path."""
    return nc.Dataset(nc_path)


def load_borehole_csv(csv_path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load borehole data from a CSV file."""
    return pd.read_csv(csv_path)


def prepare_borehole_dicts(
    df: pd.DataFrame,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], dict[str, list[float]]]:
    """Prepare elevation, SPT-N, and coordinate dictionaries keyed by ``Rep_BH_ID``."""
    elev: dict[str, list[Any]] = defaultdict(list)
    sptn: dict[str, list[Any]] = defaultdict(list)
    coor: dict[str, list[float]] = {}
    for bh_id, top_elev, bot_elev, mid_elev, spt_val, east, north in zip(
        df["Rep_BH_ID"],
        df["TopElev"],
        df["BotElev"],
        df["MidElev"],
        df["SPTN"],
        df["Easting"],
        df["Northing"],
        strict=True,
    ):
        elev[bh_id].append([top_elev, bot_elev, mid_elev])
        sptn[bh_id].append(spt_val)
        coor[bh_id] = [east, north]
    return elev, sptn, coor


def predicted_soil_along_spt(
    nc_path: str | os.PathLike[str],
    csv_path: str | os.PathLike[str],
    output_csv: str | os.PathLike[str] | None = "predicted_soil_along_spt.csv",
) -> pd.DataFrame:
    """Extract predicted lithology profiles along SPT borehole locations and save to CSV."""
    df = load_borehole_csv(csv_path)
    elev, _, coor = prepare_borehole_dicts(df)

    with load_nc_dataset(nc_path) as var:
        lito_matrix = var["Lithology"][:]
        x_coords = var["x"][:]
        y_coords = var["y"][:]
        z_coords = var["z"][:]

    coor_df_east: list[list[float]] = []
    coor_df_north: list[list[float]] = []
    predict_list: list[np.ndarray] = []
    key_list: list[list[str]] = []
    midelev: list[np.ndarray] = []

    for key in elev:
        east, north = coor[key]
        idx_east = int(np.abs(x_coords - east).argmin())
        idx_north = int(np.abs(y_coords - north).argmin())
        predict_bh = lito_matrix[:, idx_north, idx_east]
        if predict_bh.size != 0:
            midelev.append(z_coords)
            predict_list.append(predict_bh)
            coor_df_east.append([east] * len(predict_bh))
            coor_df_north.append([north] * len(predict_bh))
            key_list.append([key] * len(predict_bh))

    df2 = pd.DataFrame(
        {
            "Location ID": [j for i in key_list for j in i],
            "Easting": [j for i in coor_df_east for j in i],
            "Northing": [j for i in coor_df_north for j in i],
            "MidElev": [j for i in midelev for j in i],
            "Legend Code": [j for i in predict_list for j in i],
        }
    )
    if output_csv is not None:
        out_path = Path(output_csv)
        if out_path.parent:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        df2.to_csv(out_path, index=False)
    return df2


if __name__ == "__main__":
    # Example usage; update the paths as needed
    predicted_soil_along_spt(
        nc_path="./data/kNN_airport_250x250x2_100_distance.nc",
        csv_path="./data/airport.csv",
        output_csv="./output/predicted_soil_along_spt.csv",
    )
