from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.borehole import (
    AGSProcessor,
    assign_geocode1,
    assign_geocode2,
    cleanse_borehole_data,
    fill_missing_geocodes,
    process_ags_geology,
)


def test_ags_processor_parses_sections_cont_units_and_similar_keywords(tmp_path: Path) -> None:
    report_dir = tmp_path / "REP001"
    report_dir.mkdir()
    # Intentionally put *GEOL_GEOL2 before *GEOL_GEOL to verify exact keyword matching
    ags_content = "\n".join(
        [
            '"**HOLE"',
            '"*HOLE_ID","*HOLE_NATE","*HOLE_NATN","*HOLE_GL","*HOLE_FDEP"',
            '"<UNITS>","","m","m","m","m"',
            '"BH1","830000","820000","5.0","20.0"',
            "",
            '"**GEOL"',
            '"*HOLE_ID","*GEOL_TOP","*GEOL_BASE","*GEOL_DESC"',
            '"*GEOL_GEOL2","*GEOL_GEOL"',
            '"<UNITS>","","m","m","","",""',
            '"BH1","0.0","5.0","Soft grey","G2_A","G1_A"',
            '"<CONT>","",""," marine clay","",""',
            '"BH1","5.0","20.0","Moderately decomposed GRANITE","G2_B","G1_B"',
        ]
    )
    (report_dir / "sample.ags").write_text(ags_content, encoding="utf-8")

    processor = AGSProcessor(tmp_path)
    files = processor.find_ags_files()
    assert len(files) == 1

    configs = [
        {
            "required_sections": ["**HOLE", "**GEOL"],
            "sections": ["**HOLE", "**GEOL"],
            "keywords": [
                ["*HOLE_ID", "*HOLE_NATE", "*HOLE_NATN", "*HOLE_GL", "*HOLE_FDEP"],
                ["*HOLE_ID", "*GEOL_TOP", "*GEOL_BASE", "*GEOL_DESC", "*GEOL_GEOL", "*GEOL_GEOL2"],
            ],
        }
    ]
    out_csv = tmp_path / "geol_out.csv"
    results = processor.process(configs, [str(out_csv)])

    assert len(results) == 1
    df = results[0]
    assert df is not None
    assert len(df) == 2
    assert list(df["GEOL_GEOL"]) == ["G1_A", "G1_B"]
    assert list(df["GEOL_GEOL2"]) == ["G2_A", "G2_B"]
    assert df.loc[0, "GEOL_DESC"] == "Soft grey marine clay"
    assert list(df["Report No"]) == ["REP001", "REP001"]
    assert out_csv.exists()


def test_ags_processor_missing_section_raises(tmp_path: Path) -> None:
    processor = AGSProcessor(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        processor.extract_section([["**HOLE"], ["*HOLE_ID"], ["BH1"]], "**GEOL")


def test_ags_processor_leading_cont_does_not_wrap(tmp_path: Path) -> None:
    processor = AGSProcessor(tmp_path)
    cleaned = processor.clean_ags_lines(['"<CONT>","a"', '"**HOLE"', '"*HOLE_ID"', '"BH1"'])
    assert cleaned[-1] == ["BH1"]


def test_cleanse_borehole_data_pandas3_mixed_dtypes_and_errors(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "Rep_BH_ID": ["BH1", "BH1", "BH2", "BH2", "BH3"],
            "TopDepth": [0.0, 2.0, 0.0, 3.0, 0.0],
            "BotDepth": [2.0, 5.0, 2.0, 5.0, 4.0],
            "Depth": [5.0, 5.0, 5.0, 5.0, 6.0],
            "GeoCode2": ["Fill", "Marine deposit", "Alluvium", None, "Grade III-I rocks"],
        }
    )
    in_csv = tmp_path / "bh_in.csv"
    out_csv = tmp_path / "bh_out.csv"
    df.to_csv(in_csv, index=False)

    result = cleanse_borehole_data(in_csv, out_csv)
    assert out_csv.exists()

    # BH1 is continuous (0->2, 2->5) and reaches Depth=5.0 -> error == 0
    assert (result.loc["BH1", "error"] == 0).all()
    # BH2 has a gap (2.0 != 3.0) -> error == 1
    assert (result.loc["BH2", "error"] == 1).all()
    # BH3 is single-row with BotDepth 4.0 != Depth 6.0 -> error == 1
    assert result.loc["BH3", "error"] == 1

    # Legend code mapping
    assert list(result.loc["BH1", "Code"]) == [1, 3]
    assert list(result.loc["BH2", "Code"]) == [5, 0]
    assert result.loc["BH3", "Code"] == 10


def test_process_ags_geology_codes_and_marine_not_overwritten(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "Report No": ["R1", "R1", "R1", "R1", "R1"],
            "HOLE_ID": ["H1", "H1", "H2", "H2", "H3"],
            "HOLE_NATE": [830000.0] * 5,
            "HOLE_NATN": [820000.0] * 5,
            "HOLE_GL": [5.0] * 5,
            "HOLE_FDEP": [20.0] * 5,
            "GEOL_TOP": [0.0, 2.0, 0.0, 5.0, 0.0],
            "GEOL_BASE": [2.0, 5.0, 5.0, 10.0, 3.0],
            "GEOL_DESC": [
                "MARINED DEPOSIT soft clay",
                "Moderately decomposed GRANITE",
                "Wash boring",
                None,
                "FILL concrete fragments",
            ],
            "GEOL_LEG": ["CLAY", "GRANITE", "WB", None, "FILL"],
        }
    )
    in_csv = tmp_path / "geol_in.csv"
    out_csv = tmp_path / "geol_out.csv"
    df.to_csv(in_csv, index=False)

    res = process_ags_geology(in_csv, out_csv)
    assert out_csv.exists()
    assert list(res["GeoCode2"]) == [
        "Marine deposit",
        "Grade III-I rocks",
        "N/A",
        "N/A",
        "Fill",
    ]
    assert list(res["GeoCode1"]) == [
        "CLAY",
        "GRANITE",
        "N/A",
        "N/A",
        "GRAVEL/COBBLE/BOULDER",
    ]
    assert res.loc[0, "Rep_BH_ID"] == "R_R1 H_H1"


def test_geocode_helpers_individually() -> None:
    df = pd.DataFrame(
        {
            "GEOL_DESC": ["Strong TUFF", "completely decomposed BASALT", "Unknown rock"],
            "GEOL_LEG": [None, None, None],
        }
    )
    assign_geocode1(df)
    assign_geocode2(df)
    fill_missing_geocodes(df)
    assert list(df["GeoCode1"]) == ["TUFF", "BASALT", "OTHER ROCKS"]
    assert list(df["GeoCode2"].iloc[:2]) == ["Grade III-I rocks", "Grade V-IV rocks"]
