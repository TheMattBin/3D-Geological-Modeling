"""AGS Geology CSV Processing Script.

Processes AGS (Association of Geotechnical and Geoenvironmental Specialists) geology CSV files:
- Assigns standardized geological codes (GeoCode1 and GeoCode2) based on descriptions and legends
- Fills missing or ambiguous codes using rock-type and wash-boring rules
- Outputs a cleaned CSV with standardized codes and a unique borehole ID (Rep_BH_ID)
"""

from __future__ import annotations

import os

import pandas as pd

_ROCK_DESC_RULES: tuple[tuple[str, str], ...] = (
    ("TUFF", "TUFF"),
    ("GRANITE", "GRANITE"),
    ("BASALT", "BASALT"),
    ("GRANODIORITE", "GRANODIORITE"),
    ("RHYOLITE", "RHYOLITE"),
    ("SANDSTONE", "SILTSTONE/SANDSTONE"),
    ("SILTSTONE", "SILTSTONE/SANDSTONE"),
    ("QUART", "QUARTZOSE ROCKS"),
)

_WASH_BORING_TERMS: tuple[str, ...] = (
    "Wash boring",
    "NO RECOVERY",
    "No sample",
    "WASH BORING",
    "No core recovery",
    "VOID",
    "No recovery",
    "Empty boring",
    "Wash Boring",
)


def _classify_rock_from_desc(desc: str) -> str:
    """Classify rock type from a geological description string."""
    for token, label in _ROCK_DESC_RULES:
        if token in desc:
            return label
    return "OTHER ROCKS"


def assign_geocode1(df: pd.DataFrame) -> None:
    """Assign GeoCode1 based on geological description and legend fields."""
    desc = df["GEOL_DESC"].astype("string")
    leg = df["GEOL_LEG"].astype("string")

    if "GeoCode1" not in df.columns:
        df["GeoCode1"] = pd.Series(pd.NA, index=df.index, dtype="object")

    # Construction materials
    df.loc[
        desc.str.contains(
            r"FILL|CONCRETE|ASPHALT|BRICK|TILE|Chunam|CEMENT|FOUNDATION WORKS",
            na=False,
            case=False,
        ),
        "GeoCode1",
    ] = "CONSTRUCTION MATERIALS"
    df.loc[
        leg.str.contains(
            r"FILL|CONCRETE|ASPHALT|SURFACE|WALL|MASONRY|LST|BRICK|CEMENT GROUT|PAVIORS|STEEL",
            na=False,
            case=False,
        ),
        "GeoCode1",
    ] = "CONSTRUCTION MATERIALS"

    # Gravel/cobbles/boulder
    df.loc[
        desc.str.contains(r"GRAVEL|fragments|COBBLE|BOULDER|COBBLES", na=False, case=False),
        "GeoCode1",
    ] = "GRAVEL/COBBLE/BOULDER"
    df.loc[
        leg.str.contains(r"GRACBBZS|GRAV|BLDR|CBBL|COBB|GRAB|GRAC", na=False, case=False),
        "GeoCode1",
    ] = "GRAVEL/COBBLE/BOULDER"

    # Clay, Sand, Silt
    df.loc[desc.str.contains(r"CLAY", na=False, case=False), "GeoCode1"] = "CLAY"
    df.loc[leg.str.contains(r"CLAY", na=False, case=False), "GeoCode1"] = "CLAY"
    df.loc[desc.str.contains(r"SAND", na=False, case=False), "GeoCode1"] = "SAND"
    df.loc[leg.str.contains(r"SAND", na=False, case=False), "GeoCode1"] = "SAND"
    df.loc[desc.str.contains(r"SILT", na=False, case=False), "GeoCode1"] = "SILT"
    df.loc[leg.str.contains(r"SILT|FINE", na=False, case=False), "GeoCode1"] = "SILT"

    # Rock types
    df.loc[leg.str.contains(r"BASALT", na=False, case=False), "GeoCode1"] = "BASALT"
    df.loc[leg.str.contains(r"GRANITE", na=False, case=False), "GeoCode1"] = "GRANITE"
    df.loc[leg.str.contains(r"GRANODIO|GRANODIORITE", na=False, case=False), "GeoCode1"] = (
        "GRANODIORITE"
    )
    df.loc[leg.str.contains(r"RHYOLITE", na=False, case=False), "GeoCode1"] = "RHYOLITE"
    df.loc[desc.str.contains(r"METAREG", na=False, case=False), "GeoCode1"] = "SILTSTONE/SANDSTONE"
    df.loc[
        leg.str.contains(r"SILTSTON|SILTSTONE|SANDSTON|SANDSTONE", na=False, case=False),
        "GeoCode1",
    ] = "SILTSTONE/SANDSTONE"
    df.loc[leg.str.contains(r"TUFF|TUFFFINE", na=False, case=False), "GeoCode1"] = "TUFF"

    # Quartz, other rocks, organics
    df.loc[desc.str.contains(r"BRECCIA", na=False, case=False), "GeoCode1"] = "OTHER ROCKS"
    df.loc[
        leg.str.contains(
            r"FAULT|TRACHYTE|GABBRO|MARBLE|CONGLOM|PHYLLITE|METACON|AGGLOM|DACITE|LIMESTONE|MUDSTONE|PEGMITE|SCHIST|SHALE|SYENITE",
            na=False,
            case=False,
        ),
        "GeoCode1",
    ] = "OTHER ROCKS"
    df.loc[leg.str.contains(r"QUART|VEIN", na=False, case=False), "GeoCode1"] = "QUARTZOSE ROCKS"
    df.loc[leg.str.contains(r"BIOCLAST|CORAL|ORGANICS|PEAT", na=False, case=False), "GeoCode1"] = (
        "MUD/ORGANICS"
    )

    # Blank / no recovery
    df.loc[
        desc.str.contains(r"No sample|Wash boring|No core|WASH BORING", na=False, case=False),
        "GeoCode1",
    ] = "N/A"
    df.loc[
        leg.str.contains(r"BLANK|WASHING|WB|WASHDRILL|VOID|WASH BORING", na=False, case=False),
        "GeoCode1",
    ] = "N/A"


def assign_geocode2(df: pd.DataFrame) -> None:
    """Assign GeoCode2 based on geological description and legend fields."""
    desc = df["GEOL_DESC"].astype("string")
    leg = df["GEOL_LEG"].astype("string")

    if "GeoCode2" not in df.columns:
        df["GeoCode2"] = pd.Series(pd.NA, index=df.index, dtype="object")

    # Grade III-I rocks
    df.loc[
        desc.str.contains(
            r"moderately decomposed|slightly decomposed|moderately strong|strong",
            na=False,
            case=False,
        ),
        "GeoCode2",
    ] = "Grade III-I rocks"
    # Grade V-IV rocks
    df.loc[
        desc.str.contains(
            r"completely decomposed|highly decomposed|Very weak|Extremely weak|Moderately weak|weak",
            na=False,
            case=False,
        ),
        "GeoCode2",
    ] = "Grade V-IV rocks"
    # Other deposits/layers
    df.loc[desc.str.contains(r"BEACH DEPOSIT", na=False, case=False), "GeoCode2"] = "Beach deposit"
    df.loc[desc.str.contains(r"COLLUVIUM", na=False, case=False), "GeoCode2"] = "Colluvium"
    df.loc[desc.str.contains(r"ALLUVIUM", na=False, case=False), "GeoCode2"] = "Alluvium"
    df.loc[desc.str.contains(r"DEBRIS FLOW DEPOSIT", na=False, case=False), "GeoCode2"] = (
        "Debris flow deposit"
    )
    df.loc[desc.str.contains(r"ESTUARINE DEPOSIT", na=False, case=False), "GeoCode2"] = (
        "Estuarine deposit"
    )
    df.loc[desc.str.contains(r"RESIDUAL SOIL", na=False, case=False), "GeoCode2"] = "Residual soil"
    df.loc[
        desc.str.contains(
            r"MARINE DEPOSITS|MARINE DEPOSIT|MARINED DEPOSIT|MARINE|Marined|Marine",
            na=False,
            case=False,
        ),
        "GeoCode2",
    ] = "Marine deposit"
    df.loc[
        desc.str.contains(
            r"TOP SOIL|TOPSOIL|FILL|PAVEMENT BRICK|ASPHALT|BRICK|FILTER MATERIAL|GRANITE TILE|ROAD BASE|FOUNDATION WORKS|CEMENT|CONCRETE",
            na=False,
            case=False,
        ),
        "GeoCode2",
    ] = "Fill"
    df.loc[
        leg.str.contains(
            r"FILL|CONCRETE|ASPHALT|SURFACE|WALL|MASONRY|LST|TOPSOIL", na=False, case=False
        ),
        "GeoCode2",
    ] = "Fill"
    df.loc[
        desc.str.contains(
            r"CAVITY INFILL|FAULT GOUGE|POND DEPOSIT|LACUSTRINE DEPOSIT|SURFACE KARST|FAULT|KARSTIC DEPOSIT",
            na=False,
            case=False,
        ),
        "GeoCode2",
    ] = "Others"


def fill_missing_geocodes(df: pd.DataFrame) -> None:
    """Fill missing or ambiguous GeoCode1/GeoCode2 values using additional logic."""
    if "GeoCode1" not in df.columns:
        df["GeoCode1"] = pd.Series(pd.NA, index=df.index, dtype="object")
    if "GeoCode2" not in df.columns:
        df["GeoCode2"] = pd.Series(pd.NA, index=df.index, dtype="object")

    desc_series = df["GEOL_DESC"]
    desc_str = desc_series.fillna("").astype(str)

    # Set GeoCode2 to N/A for wash-boring / no-recovery N/A GeoCode1 rows
    has_wash_term = desc_str.apply(lambda d: any(term in d for term in _WASH_BORING_TERMS))
    not_cd = ~desc_str.str.contains("completely decomposed", regex=False)
    wash_mask = (df["GeoCode1"] == "N/A") & has_wash_term & not_cd
    df.loc[wash_mask, "GeoCode2"] = "N/A"

    # Fill missing GeoCode1 or refine Grade III-I rock GeoCode1 based on description
    rock_update_mask = df["GeoCode1"].isna() | (df["GeoCode2"] == "Grade III-I rocks")
    if rock_update_mask.any():
        df.loc[rock_update_mask, "GeoCode1"] = desc_str.loc[rock_update_mask].apply(
            _classify_rock_from_desc
        )

    # If GEOL_DESC is missing, set both codes to N/A
    missing_desc = desc_series.isna()
    df.loc[missing_desc, ["GeoCode1", "GeoCode2"]] = "N/A"


def process_ags_geology(
    input_csv: str | os.PathLike[str],
    output_csv: str | os.PathLike[str] | None = "test2.csv",
) -> pd.DataFrame:
    """Process AGS geology CSV, assign GeoCode1 and GeoCode2, and output cleaned CSV."""
    df = pd.read_csv(input_csv)
    df = df.drop_duplicates()
    df = df.dropna(
        subset=["HOLE_NATE", "HOLE_NATN", "HOLE_GL", "HOLE_FDEP", "GEOL_TOP", "GEOL_BASE"]
    ).copy()
    assign_geocode1(df)
    assign_geocode2(df)
    fill_missing_geocodes(df)

    # Fill missing values only in string/object columns (pandas 3.x compatible)
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(str_cols) > 0:
        df[str_cols] = df[str_cols].fillna("N/A")

    df["Rep_BH_ID"] = "R_" + df["Report No"].astype(str) + " H_" + df["HOLE_ID"].astype(str)
    if output_csv is not None:
        df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    """Example usage; update the path as needed."""
    process_ags_geology(
        input_csv="./data/GEOLcomb.csv",
        output_csv="test2.csv",
    )


if __name__ == "__main__":
    main()
