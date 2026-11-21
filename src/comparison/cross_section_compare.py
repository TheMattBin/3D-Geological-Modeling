"""Utilities for comparing and visualizing borehole and cross-section predictions."""

from __future__ import annotations

import os
from collections import OrderedDict, defaultdict

import matplotlib.colors
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd

DEFAULT_LITHOLOGY_MAP: dict[int, str] = {
    0: "Water",
    1: "Fill",
    2: "Marine deposit",
    3: "Alluvium",
    4: "Grade V-IV rocks",
}


class SectionComparison:
    """Compare and visualize borehole or section plane predictions from 3D NetCDF models."""

    @staticmethod
    def extract_predicted_borehole(
        ds: nc.Dataset,
        borehole_csv: str | os.PathLike[str],
        output_csv: str | os.PathLike[str] | None = None,
    ) -> pd.DataFrame:
        """Generate predicted borehole lithology and entropy from a 3D model and save to CSV."""
        df = pd.read_csv(borehole_csv)
        coor: dict[str, tuple[float, float]] = {}
        for loc_id, east, north in zip(
            df["Location ID"], df["Easting"], df["Northing"], strict=True
        ):
            coor[loc_id] = (east, north)

        # Read NetCDF variables once instead of per borehole
        lito_matrix = ds["Lithology"][:]
        entropy_matrix = ds["Information Entropy"][:]
        x_coords = ds["x"][:]
        y_coords = ds["y"][:]
        z_coords = ds["z"][:]

        coor_df_east: list[list[float]] = []
        coor_df_north: list[list[float]] = []
        predict_list: list[np.ndarray] = []
        predict_entropy: list[np.ndarray] = []
        key_list: list[list[str]] = []

        for key, (east, north) in coor.items():
            idx_east = int(np.abs(x_coords - east).argmin())
            idx_north = int(np.abs(y_coords - north).argmin())
            predict_bh = lito_matrix[:, idx_north, idx_east]
            predict_ent = entropy_matrix[:, idx_north, idx_east]
            if predict_bh.size != 0:
                predict_list.append(predict_bh)
                predict_entropy.append(predict_ent)
                coor_df_east.append([east] * len(predict_bh))
                coor_df_north.append([north] * len(predict_bh))
                key_list.append([key] * len(predict_bh))

        top_elev_single = list(z_coords + 0.5)
        bot_elev_single = list(z_coords[1:] + 0.5) + [z_coords[-1] - 0.5]
        n_bh = len(predict_list)

        df2 = pd.DataFrame(
            {
                "Location ID": [j for i in key_list for j in i],
                "Easting": [j for i in coor_df_east for j in i],
                "Northing": [j for i in coor_df_north for j in i],
                "TopElev": top_elev_single * n_bh,
                "BotElev": bot_elev_single * n_bh,
                "Legend Code": [j for i in predict_list for j in i],
                "Information Entropy": [j for i in predict_entropy for j in i],
            }
        )
        df2["Lithology"] = df2["Legend Code"].map(DEFAULT_LITHOLOGY_MAP).fillna("Grade III-I rocks")
        df2["Ground Level"] = ""
        df2["Final Depth"] = ""
        if output_csv is not None:
            df2.to_csv(output_csv, index=False)
        return df2

    @staticmethod
    def extract_predicted_section(
        ds: nc.Dataset,
        pt_csv: str | os.PathLike[str],
        output_csv: str | os.PathLike[str] | None = None,
    ) -> pd.DataFrame:
        """Generate predicted lithology and entropy for a set of section points and save to CSV."""
        df = pd.read_csv(pt_csv)

        # Read NetCDF variables once instead of per section point
        lito_matrix = ds["Lithology"][:]
        entropy_matrix = ds["Information Entropy"][:]
        x_coords = ds["x"][:]
        y_coords = ds["y"][:]
        z_coords = ds["z"][:]

        coor_df_east: list[list[float]] = []
        coor_df_north: list[list[float]] = []
        predict_list: list[np.ndarray] = []
        predict_entropy: list[np.ndarray] = []

        for east, north in zip(df["Easting"], df["Northing"], strict=True):
            idx_east = int(np.abs(x_coords - east).argmin())
            idx_north = int(np.abs(y_coords - north).argmin())
            predict_bh = lito_matrix[:, idx_north, idx_east]
            predict_ent = entropy_matrix[:, idx_north, idx_east]
            if predict_bh.size != 0:
                predict_list.append(predict_bh)
                predict_entropy.append(predict_ent)
                coor_df_east.append([east] * len(predict_bh))
                coor_df_north.append([north] * len(predict_bh))

        top_elev_single = list(z_coords + 0.5)
        bot_elev_single = list(z_coords[1:] + 0.5) + [z_coords[-1] - 0.5]
        n_pts = len(predict_list)

        df2 = pd.DataFrame(
            {
                "Easting": [j for i in coor_df_east for j in i],
                "Northing": [j for i in coor_df_north for j in i],
                "TopElev": top_elev_single * n_pts,
                "BotElev": bot_elev_single * n_pts,
                "Legend Code": [j for i in predict_list for j in i],
                "Information Entropy": [j for i in predict_entropy for j in i],
            }
        )
        df2["Lithology"] = df2["Legend Code"].map(DEFAULT_LITHOLOGY_MAP).fillna("Grade III-I rocks")
        df2["Ground Level"] = ""
        df2["Final Depth"] = ""
        if output_csv is not None:
            df2.to_csv(output_csv, index=False)
        return df2

    @staticmethod
    def extract_section_planes(
        df: pd.DataFrame,
        skip_layers: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract lithology and entropy 2D planes from a section comparison DataFrame."""
        code: dict[tuple[float, float], list[float]] = defaultdict(list)
        entropy_vals: dict[tuple[float, float], list[float]] = defaultdict(list)
        for east, north, legend, ent in zip(
            df["Easting"],
            df["Northing"],
            df["Legend Code"],
            df["Information Entropy"],
            strict=True,
        ):
            key = (east, north)
            code[key].append(legend)
            entropy_vals[key].append(float(ent))
        section_plane = [code[key][skip_layers:] for key in code]
        entropy_plane = [entropy_vals[key][skip_layers:] for key in entropy_vals]
        return np.transpose(np.asarray(section_plane)), np.transpose(np.asarray(entropy_plane))

    @staticmethod
    def plot_section_planes(
        section_planes: list[np.ndarray],
        entropy_planes: list[np.ndarray],
        extent: list[float],
        colors: list[str] | None = None,
        entropy_index: int | None = None,
        show: bool = True,
        save_path: str | os.PathLike[str] | None = None,
    ) -> plt.Figure:
        """Plot lithology and entropy planes for one or more models."""
        n_models = len(section_planes)
        fig, axes = plt.subplots(nrows=n_models + 1, ncols=1, sharex=True, sharey=True)
        axes_arr = np.atleast_1d(axes)
        if colors is None:
            colors = ["#002060", "#0070C0", "#66FFFF", "#FFFF00", "#FFC000", "#FF0000"]
        cmap = matplotlib.colors.ListedColormap(colors)
        for i, section in enumerate(section_planes):
            axes_arr[i].imshow(section, aspect="auto", cmap=cmap, extent=extent)
        idx = (1 if len(entropy_planes) > 1 else 0) if entropy_index is None else entropy_index
        axes_arr[-1].imshow(entropy_planes[idx], aspect="auto", cmap=cmap, extent=extent)
        axes_arr[-1].set_xlabel("Distance (m)")
        fig.supylabel("Elevation (m)")
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    @staticmethod
    def plot_entropy_plane_for_boreholes(
        df: pd.DataFrame,
        section_plane_ori: set[str] | list[str],
        pt_check_csv: str | os.PathLike[str] | None = None,
        show_plot: bool = True,
        skip_layers: int = 20,
        save_path: str | os.PathLike[str] | None = None,
    ) -> plt.Figure:
        """Visualize entropy plane for a section comparison DataFrame (borehole mode)."""
        reflist = list(section_plane_ori)
        ref_set = set(reflist)
        entropy_vals: dict[str, list[float]] = defaultdict(list)
        east_x: dict[str, list[float]] = defaultdict(list)
        north_y: dict[str, list[float]] = defaultdict(list)
        for loc_id, ent, east, north in zip(
            df["Location ID"],
            df["Information Entropy"],
            df["Easting"],
            df["Northing"],
            strict=True,
        ):
            if loc_id in ref_set:
                entropy_vals[loc_id].append(float(ent))
                east_x[loc_id].append(east)
                north_y[loc_id].append(north)

        if pt_check_csv is not None:
            df_pt = pd.DataFrame(
                {
                    "Easting": [j for i in east_x.values() for j in i],
                    "Northing": [j for i in north_y.values() for j in i],
                }
            )
            df_pt.to_csv(pt_check_csv, index=False)

        entropy_ordered = OrderedDict(
            sorted(entropy_vals.items(), key=lambda pair: reflist.index(pair[0]))
        )
        entropy_plane = [
            vals[skip_layers:] if len(vals) > skip_layers else vals
            for vals in entropy_ordered.values()
        ]
        entropy_plane_trans = np.transpose(np.asarray(entropy_plane))

        fig, ax = plt.subplots()
        en_color = ax.imshow(entropy_plane_trans, aspect="auto", cmap=plt.get_cmap("jet"))
        fig.colorbar(en_color, ax=ax, orientation="horizontal")
        if save_path is not None:
            fig.savefig(save_path)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return fig


if __name__ == "__main__":
    pass
