"""Borehole data cleansing, depth validation, and legend code assignment."""

from __future__ import annotations

import os

import pandas as pd

LEGEND_CODE_RULES: tuple[tuple[str, int], ...] = (
    ("N/A", 0),
    ("Fill", 1),
    ("Beach deposit", 2),
    ("Marine deposit", 3),
    ("Estuarine deposit", 4),
    ("Alluvium", 5),
    ("Debris flow deposit", 6),
    ("Colluvium", 7),
    ("Residual soil", 8),
    ("Grade V-IV rocks", 9),
    ("Grade III-I rocks", 10),
    ("Others", 11),
)


def _fill_string_columns(df: pd.DataFrame, value: str = "N/A") -> pd.DataFrame:
    """Fill missing values in string/object columns without mutating numeric dtypes."""
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(str_cols) > 0:
        df[str_cols] = df[str_cols].fillna(value)
    return df


def cleanse_borehole_data(
    input_csv: str | os.PathLike[str],
    output_csv: str | os.PathLike[str] | None = "test5.csv",
) -> pd.DataFrame:
    """Cleanse borehole data, remove duplicates, check depth errors, and assign legend codes."""
    df = pd.read_csv(input_csv)
    df = df.drop_duplicates().copy()
    df = _fill_string_columns(df, value="N/A")

    df["error"] = 0
    for _, group in df.groupby("Rep_BH_ID", sort=False):
        has_error = False
        if len(group) >= 2:
            top = group["TopDepth"]
            prev_bot = group["BotDepth"].shift()
            if ((prev_bot - top).iloc[1:] != 0).any():
                has_error = True
        if group["BotDepth"].iloc[-1] != group["Depth"].iloc[-1]:
            has_error = True
        if has_error:
            df.loc[group.index, "error"] = 1

    df = df.set_index("Rep_BH_ID")

    # Assign Legend Code from GeoCode2
    geocode2 = df["GeoCode2"].astype("string").fillna("N/A")
    for pattern, code in LEGEND_CODE_RULES:
        df.loc[geocode2.str.contains(pattern, na=False, regex=False), "Code"] = code

    if output_csv is not None:
        df.to_csv(output_csv)
    return df


def main() -> None:
    # Example usage; update the path as needed
    cleanse_borehole_data(
        input_csv="BH_20250962.csv",
        output_csv="test5.csv",
    )


if __name__ == "__main__":
    main()
