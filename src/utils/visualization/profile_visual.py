"""Visualization helpers for borehole lithology profiles and SPT-N profiles."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.colors as colors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FACIES_COLOR_BAR: tuple[str, ...] = (
    "white",
    "darkgreen",
    "skyblue",
    "yellow",
    "pink",
    "red",
    "blue",
    "cyan",
    "purple",
    "orange",
    "lightgreen",
    "grey",
)


class GeoProfileVisualizer:
    """Visualize borehole lithology profiles and SPT-N depth profiles."""

    @staticmethod
    def load_data(csv_path: str | os.PathLike[str]) -> pd.DataFrame:
        """Load data from a CSV file."""
        return pd.read_csv(csv_path)

    @staticmethod
    def prepare_borehole_depth_and_code(
        df: pd.DataFrame,
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]], dict[str, int]]:
        """Prepare depth, code, and color_map dictionaries from DataFrame."""
        depth: dict[str, list[Any]] = defaultdict(list)
        code: dict[str, list[Any]] = defaultdict(list)
        color_map: dict[str, int] = {}
        for loc_id, depth_top, depth_base, legend_code, geo_code2 in zip(
            df["Location ID"],
            df["Depth Top"],
            df["Depth Base"],
            df["Legend Code"],
            df["Geology Code 2"],
            strict=True,
        ):
            depth[loc_id].append(depth_top)
            depth[loc_id].append(depth_base)
            code[loc_id].append(legend_code)
            color_map[geo_code2] = int(legend_code)
        return depth, code, color_map

    @staticmethod
    def plot_borehole_profile(
        soil: list[int],
        depth: list[float],
        color_map: dict[str, int],
        key: str,
        output_dir: str | os.PathLike[str] = "./output",
    ) -> Path:
        """Plot and save a borehole lithology profile image."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(4, 8))
        cluster = np.expand_dims(soil, 1)
        cmap_facies = colors.ListedColormap(list(FACIES_COLOR_BAR), "indexed")
        ax.imshow(
            cluster,
            interpolation="none",
            aspect="auto",
            cmap=cmap_facies,
            vmin=1,
            vmax=len(FACIES_COLOR_BAR),
            extent=[0, 1, float(np.max(depth)), float(np.min(depth))],
        )
        ax.tick_params(bottom=False, labelbottom=False)
        soil_set = set(soil)
        hands = []
        for label, code_idx in color_map.items():
            if code_idx in soil_set:
                clamped = max(1, min(int(code_idx), len(FACIES_COLOR_BAR)))
                hands.append(mpatches.Patch(color=FACIES_COLOR_BAR[clamped - 1], label=label))
        if hands:
            ax.legend(handles=hands, loc="best", fontsize=8)
        out_file = out_dir / f"{key}.png"
        fig.savefig(out_file)
        plt.close(fig)
        return out_file

    @staticmethod
    def prepare_spt_depth(
        df: pd.DataFrame,
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Prepare depth and SPT-N dictionaries from DataFrame."""
        depth: dict[str, list[float]] = defaultdict(list)
        spt_n: dict[str, list[float]] = defaultdict(list)
        for loc_id, dep, n2 in zip(df["Location ID"], df["Depth"], df["N2"], strict=True):
            depth[loc_id].append(dep)
            spt_n[loc_id].append(n2)
        return depth, spt_n

    @staticmethod
    def plot_spt_profile(
        spt: list[float],
        top: list[float],
        key: str,
        output_dir: str | os.PathLike[str] = "./output_spt",
    ) -> Path:
        """Plot and save an SPT-N profile image."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots()
        ax.plot(spt, top, "k-")
        ax.set_ylabel("Depth (m)")
        ax.set_xlabel("SPT-N (blows/m)")
        ax.set_title(f"Depth against SPT-N Graph of {key}")
        max_spt = max(spt) if max(spt) > 0 else 1.0
        max_top = max(top) if max(top) > 0 else 1.0
        ax.axis([0, max_spt, max_top, 0])
        out_file = out_dir / f"{key}.png"
        fig.savefig(out_file)
        plt.close(fig)
        return out_file

    @classmethod
    def plot_all_borehole_profiles(
        cls,
        csv_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str] = "./output",
    ) -> list[Path]:
        """Process borehole data and generate lithology profile plots for all boreholes."""
        df = cls.load_data(csv_path)
        depth, code, color_map = cls.prepare_borehole_depth_and_code(df)
        saved: list[Path] = []
        for key in depth:
            if "/" in key:
                continue
            depth_tmp = list(set(depth[key]))
            saved.append(
                cls.plot_borehole_profile(code[key], depth_tmp, color_map, key, output_dir)
            )
        return saved

    @classmethod
    def plot_all_spt_profiles(
        cls,
        csv_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str] = "./output_spt",
    ) -> list[Path]:
        """Process SPT data and generate SPT-N profile plots for all boreholes."""
        df = cls.load_data(csv_path)
        depth, spt_n = cls.prepare_spt_depth(df)
        saved: list[Path] = []
        for key in depth:
            if "/" in key:
                continue
            spt_tmp = list(spt_n[key])
            dep_tmp = list(depth[key])
            if len(spt_tmp) >= 2:
                saved.append(cls.plot_spt_profile(spt_tmp, dep_tmp, key, output_dir))
        return saved


if __name__ == "__main__":
    # Example usage:
    # GeoProfileVisualizer.plot_all_borehole_profiles(csv_path="./data/MHags_V6.csv", output_dir="./output")
    # GeoProfileVisualizer.plot_all_spt_profiles(csv_path="./data/SPT_450.csv", output_dir="./output_spt")
    pass
