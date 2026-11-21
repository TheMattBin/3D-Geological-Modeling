"""Utilities for combining and separating geotechnical datasets (SPT, CPT, shearbox)."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import pandas as pd


class GeoDataCombiner:
    """Utility class for combining geotechnical datasets (SPT, CPT, shearbox, etc.)."""

    @staticmethod
    def combine_geo_spt_shearbox(
        spt_geo_comb_csv: str | os.PathLike[str],
        shb_csv: str | os.PathLike[str],
        output_csv: str | os.PathLike[str] | None = "sptgeo_comb_tri.csv",
    ) -> pd.DataFrame:
        """Merge SPT-geo combined data with shearbox data and filter by depth."""
        spt_geo_comb_df = pd.read_csv(spt_geo_comb_csv)
        shb_data = pd.read_csv(shb_csv)
        df_comb = spt_geo_comb_df.merge(shb_data, left_on="Hole ID", right_on="HOLE_ID")
        df_comb = df_comb[
            (df_comb["Depth Top"] <= df_comb["SAMP_TOP"])
            & (df_comb["SAMP_TOP"] < df_comb["Depth Base"])
        ]
        if output_csv is not None:
            df_comb.to_csv(output_csv, index=False)
        return df_comb

    @staticmethod
    def combine_cpt_spt(
        spt_csv: str | os.PathLike[str],
        cpt_csv: str | os.PathLike[str],
        cpt_csv_list: list[str] | None = None,
        output_csv: str | os.PathLike[str] | None = "combine_cpt_spt.csv",
    ) -> pd.DataFrame:
        """Combine SPT and CPT data, compute mean Qc per SPT interval, and save to CSV."""
        _ = cpt_csv_list  # Retained for backwards-compatible signature
        sptdata = pd.read_csv(spt_csv)
        drop_cols = [c for c in ("BH_Type", "Report No.", "Hole ID") if c in sptdata.columns]
        if drop_cols:
            sptdata = sptdata.drop(columns=drop_cols)
        sptdata = sptdata.sort_values(by=["Easting_x", "Northing_x"]).reset_index(drop=True)

        cptdata = pd.read_csv(cpt_csv)
        cptdata = cptdata.sort_values(by=["Easting", "Northing"]).reset_index(drop=True)

        cpt_elev: dict[tuple[float, float], list[float]] = defaultdict(list)
        for east, north, elev in zip(
            cptdata["Easting"], cptdata["Northing"], cptdata["ElevCPT"], strict=True
        ):
            cpt_elev[(east, north)].append(elev)

        spt_elev: dict[tuple[float, float], list[list[Any]]] = defaultdict(list)
        qc_to_append: dict[tuple[float, float], list[float]] = defaultdict(list)
        seen_intervals: dict[tuple[float, float], set[tuple[Any, Any]]] = defaultdict(set)
        spt_frames: list[pd.DataFrame] = []

        for key in cpt_elev:
            dist_sq = (sptdata["Easting_x"] - key[0]) ** 2 + (sptdata["Northing_x"] - key[1]) ** 2
            tmpdf = sptdata[dist_sq <= 12100]
            if tmpdf.empty:
                continue
            spt_frames.append(tmpdf)
            for east_x, north_x, top_y, bot_y in zip(
                tmpdf["Easting_x"],
                tmpdf["Northing_x"],
                tmpdf["TopElev_y"],
                tmpdf["BotElev_y"],
                strict=True,
            ):
                interval = [top_y, bot_y]
                # NaN-aware dedupe key matching pandas drop_duplicates semantics
                interval_key = (
                    None if pd.isna(top_y) else top_y,
                    None if pd.isna(bot_y) else bot_y,
                )
                loc_key = (east_x, north_x)
                if interval_key not in seen_intervals[loc_key]:
                    seen_intervals[loc_key].add(interval_key)
                    spt_elev[loc_key].append(interval)

        if not spt_frames:
            empty_df = pd.DataFrame(columns=[*sptdata.columns, "East", "North", "qc"])
            if output_csv is not None:
                empty_df.to_csv(output_csv, index=False)
            return empty_df

        for k, intervals in spt_elev.items():
            dist_sq = (cptdata["Easting"] - k[0]) ** 2 + (cptdata["Northing"] - k[1]) ** 2
            tmpdf = cptdata[dist_sq <= 12100]
            for top_y, bot_y in intervals:
                tmp_av = tmpdf[(bot_y <= tmpdf["ElevCPT"]) & (tmpdf["ElevCPT"] <= top_y)]
                ave_qc = float(tmp_av["Qc"].mean(axis=0))
                qc_to_append[k].append(ave_qc)

        spt_df = pd.concat(spt_frames, sort=False)
        spt_df = spt_df.drop_duplicates(
            subset=["Easting_x", "Northing_x", "TopElev_y", "BotElev_y"]
        ).copy()

        # Map each unique (Easting_x, Northing_x, TopElev_y, BotElev_y) to its computed qc
        qc_lookup: dict[tuple[Any, Any, Any, Any], float] = {}
        for k, intervals in spt_elev.items():
            for (top_y, bot_y), qc_val in zip(intervals, qc_to_append[k], strict=True):
                key_4 = (
                    k[0],
                    k[1],
                    None if pd.isna(top_y) else top_y,
                    None if pd.isna(bot_y) else bot_y,
                )
                qc_lookup[key_4] = qc_val

        spt_df["East"] = spt_df["Easting_x"]
        spt_df["North"] = spt_df["Northing_x"]
        spt_df["qc"] = [
            qc_lookup[
                (
                    east_x,
                    north_x,
                    None if pd.isna(top_y) else top_y,
                    None if pd.isna(bot_y) else bot_y,
                )
            ]
            for east_x, north_x, top_y, bot_y in zip(
                spt_df["Easting_x"],
                spt_df["Northing_x"],
                spt_df["TopElev_y"],
                spt_df["BotElev_y"],
                strict=True,
            )
        ]

        if output_csv is not None:
            spt_df.to_csv(output_csv, index=False)
        return spt_df


class GeoDataSeparator:
    """Utility class for separating geotechnical data into multi-sheet Excel files."""

    @staticmethod
    def separate_cpt_sheets(
        csv_path: str | os.PathLike[str],
        output_prefix: str = "output_CPT_",
        group_size: int = 5,
    ) -> list[str]:
        """Separate CPT data into Excel files, each containing up to ``group_size`` sheets."""
        cptdf = pd.read_csv(csv_path)
        idx = [i for i, val in enumerate(cptdf["Check"]) if val == 1]
        idx.append(len(cptdf["Check"]))
        df_sep = [
            cptdf.iloc[idx[j] : idx[j + 1]].dropna(subset=["STCN_FRES"])
            for j in range(len(idx) - 1)
        ]
        created_files: list[str] = []
        for k in range(0, len(df_sep), group_size):
            out_path = f"{output_prefix}{k}.xlsx"
            with pd.ExcelWriter(out_path) as writer:
                for w in range(k, min(k + group_size, len(df_sep))):
                    df_sep[w].to_excel(writer, sheet_name=f"Sheet_name_{w}")
            created_files.append(out_path)
        return created_files


if __name__ == "__main__":
    pass
