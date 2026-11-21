"""Visual comparison of predicted vs. observed borehole lithology logs."""

from __future__ import annotations

import os
from collections import defaultdict

import matplotlib.colors
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd


def compare_borehole_logs(
    nc_path: str | os.PathLike[str],
    csv_path: str | os.PathLike[str],
    z_slice: slice | None = slice(9, -14),
    show: bool = True,
    save_path: str | os.PathLike[str] | None = None,
) -> plt.Figure:
    """Plot predicted vs. observed lithology columns side by side for each borehole."""
    df = pd.read_csv(csv_path)
    code: dict[tuple[float, float], list[float]] = defaultdict(list)
    for east, north, legend in zip(df["Easting"], df["Northing"], df["Legend Code"], strict=True):
        code[(east, north)].append(legend)

    if not code:
        raise ValueError("Input CSV contains no borehole records to compare.")

    with nc.Dataset(nc_path) as var:
        lito_matrix = var["Lithology"][:]
        x_coords = var["x"][:]
        y_coords = var["y"][:]

    predict_bh_list = []
    ori_bh_list = []
    for (east, north), val in code.items():
        idx_east = int(np.abs(x_coords - east).argmin())
        idx_north = int(np.abs(y_coords - north).argmin())
        col = lito_matrix[:, idx_north, idx_east]
        if z_slice is not None and col[z_slice].size > 0:
            col = col[z_slice]
        predict_bh_list.append(np.reshape(col, (-1, 1)))
        ori_bh_list.append(np.reshape(np.asarray(val), (-1, 1)))

    fig, axes = plt.subplots(nrows=1, ncols=2 * len(predict_bh_list), sharex=True, sharey=True)
    axes_arr = np.atleast_1d(axes)
    colors = ["#ff8000", "#ffa54d", "#ffff00"]
    cmap = matplotlib.colors.ListedColormap(colors)
    for i, (pred_bh, ori_bh) in enumerate(zip(predict_bh_list, ori_bh_list, strict=True)):
        axes_arr[2 * i].imshow(pred_bh, aspect="auto", cmap=cmap, extent=[0, 1, 40, 0])
        axes_arr[2 * i + 1].imshow(ori_bh, aspect="auto", cmap=cmap, extent=[0, 1, 40, 0])
        axes_arr[2 * i].get_yaxis().set_visible(False)
        axes_arr[2 * i + 1].get_yaxis().set_visible(False)
        axes_arr[2 * i].get_xaxis().set_visible(False)
        axes_arr[2 * i + 1].get_xaxis().set_visible(False)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main() -> None:
    nc_path = "kNN_airport_250x250x2_GeoTech100 distance.nc"
    csv_path = "Model Comparison/comp2.csv"
    compare_borehole_logs(nc_path, csv_path)


if __name__ == "__main__":
    main()
