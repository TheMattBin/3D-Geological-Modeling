from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


class AGSProcessor:
    """Parser and processor for AGS (Association of Geotechnical and Geoenvironmental Specialists) files."""

    def __init__(self, base_path: str | os.PathLike[str]):
        self.base_path = Path(base_path)

    def find_ags_files(self) -> list[str]:
        agsfile_list: list[str] = []
        for entry in sorted(self.base_path.iterdir()):
            if entry.is_dir():
                agsfile_list.extend(str(p) for p in sorted(entry.glob("*.ags")))
        return agsfile_list

    def clean_ags_lines(self, lines: list[str]) -> list[list[str]]:
        delimiters = '","'
        agsdata = [re.split(delimiters, adata) for adata in lines]
        for idx in range(len(agsdata)):
            agsdata[idx] = [
                adata.replace('"', "").strip().replace("?", "") for adata in agsdata[idx]
            ]

        # Remove empty rows
        emptyid = [i for i, adata in enumerate(agsdata) if len(adata) == 1 and len(adata[0]) == 0]
        for idx in sorted(emptyid, reverse=True):
            del agsdata[idx]

        # Combine consecutive * (heading) rows
        ssid = [
            i
            for i, adata in enumerate(agsdata)
            if adata and ("*" in adata[0]) and ("**" not in adata[0])
        ]
        ssid.sort(reverse=True)
        for idx, sidx in enumerate(ssid[:-1]):
            if sidx == ssid[idx + 1] + 1:
                agsdata[ssid[idx + 1]] += agsdata[sidx]
                del agsdata[sidx]

        # Combine <CONT> rows into the preceding row
        contid = [i for i, adata in enumerate(agsdata) if adata and "<CONT>" in adata[0]]
        contid.sort(reverse=True)
        for idx in contid:
            if idx == 0:
                continue
            prev_row = agsdata[idx - 1]
            curr_row = agsdata[idx]
            diff = abs(len(prev_row) - len(curr_row))
            if len(prev_row) > len(curr_row):
                curr_row.extend([""] * diff)
            elif len(prev_row) < len(curr_row):
                prev_row.extend([""] * diff)
            # Replace '<CONT>' marker in first cell when concatenating
            cont_cells = [curr_row[0].replace("<CONT>", ""), *curr_row[1:]]
            agsdata[idx - 1] = [
                f"{a} {b}" if (a and b) else (a + b)
                for a, b in zip(prev_row, cont_cells, strict=True)
            ]
            del agsdata[idx]

        # Remove <UNITS> rows
        unitid = [i for i, adata in enumerate(agsdata) if adata and "<UNITS>" in adata[0]]
        for idx in sorted(unitid, reverse=True):
            del agsdata[idx]

        # Remove ',' in keywords
        for data in agsdata:
            for i, w in enumerate(data):
                if "," in w and "*" in w:
                    data[i] = w.replace(",", "")

        return agsdata

    def extract_section(self, agsdata: list[list[str]], section: str) -> list[list[str]]:
        dsid = [i for i, t in enumerate(agsdata) if t and "**" in t[0]]
        dsid.append(len(agsdata))
        matches = [i for i, t in enumerate(agsdata) if t and t[0] == section]
        if not matches:
            raise ValueError(f"Section {section!r} not found in AGS data.")
        sid = matches[0]
        eid = dsid[dsid.index(sid) + 1]
        return agsdata[sid:eid]

    def extract_keywords(self, data: list[list[str]], keywords: list[str]) -> list[str]:
        if len(data) < 2:
            return []
        header = set(data[1])
        return [k for k in keywords if k in header]

    def build_dict(self, data: list[list[str]], keywords: list[str]) -> dict[str, list[Any]]:
        d: dict[str, list[Any]] = {}
        header = data[1]
        col_index = {hd: i for i, hd in enumerate(header)}
        for kwi in keywords:
            if kwi not in col_index:
                raise KeyError(f"Keyword {kwi!r} not found in section header.")
            kws = kwi.replace("*", "")
            kw_cid = col_index[kwi]
            d[kws] = [hd[kw_cid] if kw_cid < len(hd) else "" for hd in data[2:]]
        return d

    def process(
        self,
        section_configs: list[dict[str, Any]],
        output_files: list[str] | None = None,
    ) -> list[pd.DataFrame | None]:
        agsfile_list = self.find_ags_files()
        results: list[list[pd.DataFrame]] = [[] for _ in section_configs]
        for agsfile in agsfile_list:
            report_no = Path(agsfile).parent.name
            with open(agsfile, encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            agsdata = self.clean_ags_lines(lines)
            available_sections = {row[0] for row in agsdata if row}
            for idx, config in enumerate(section_configs):
                if all(sec in available_sections for sec in config["required_sections"]):
                    dfs = []
                    for sec, kw_list in zip(config["sections"], config["keywords"], strict=True):
                        data = self.extract_section(agsdata, sec)
                        kws = self.extract_keywords(data, kw_list)
                        dct = self.build_dict(data, kws)
                        dfs.append(pd.DataFrame(dct))
                    if not dfs:
                        continue
                    # Join all DataFrames on HOLE_ID
                    df = dfs[0]
                    for d in dfs[1:]:
                        df = df.join(d.set_index("HOLE_ID"), on="HOLE_ID")
                    df["Report No"] = report_no
                    results[idx].append(df)

        combined: list[pd.DataFrame | None] = [
            pd.concat(frames, ignore_index=True, sort=False) if frames else None
            for frames in results
        ]

        if output_files:
            for df_out, out_path in zip(combined, output_files, strict=False):
                if df_out is not None:
                    df_out.to_csv(out_path, index=False)

        return combined


# Example usage for borehole geology and SPT
if __name__ == "__main__":
    processor = AGSProcessor(base_path=os.getcwd())
    section_configs = [
        {  # Geology
            "required_sections": ["**HOLE", "**GEOL"],
            "sections": ["**HOLE", "**GEOL"],
            "keywords": [
                [
                    "*HOLE_ID",
                    "*HOLE_TYPE",
                    "*HOLE_NATE",
                    "*HOLE_NATN",
                    "*HOLE_GL",
                    "*HOLE_FDEP",
                    "*HOLE_ORNT",
                    "*HOLE_INCL",
                ],
                [
                    "*HOLE_ID",
                    "*GEOL_TOP",
                    "*GEOL_BASE",
                    "*GEOL_DESC",
                    "*GEOL_LEG",
                    "*GEOL_GEOL",
                    "*GEOL_GEOL2",
                    "*GEOL_STAT",
                ],
            ],
        },
        {  # SPT
            "required_sections": ["**HOLE", "**ISPT"],
            "sections": ["**HOLE", "**ISPT"],
            "keywords": [
                [
                    "*HOLE_ID",
                    "*HOLE_TYPE",
                    "*HOLE_NATE",
                    "*HOLE_NATN",
                    "*HOLE_GL",
                    "*HOLE_FDEP",
                    "*HOLE_ORNT",
                    "*HOLE_INCL",
                ],
                [
                    "*HOLE_ID",
                    "*ISPT_TOP",
                    "*ISPT_NVAL",
                    "*ISPT_NPEN",
                    "*ISPT_SEAT",
                    "*ISPT_MAIN",
                    "*ISPT_CAS",
                    "*ISPT_WAT",
                    "*ISPT_TYPE",
                    "*ISPT_REM",
                    "*ISPT_INC1",
                    "*ISPT_INC2",
                    "*ISPT_INC3",
                    "*ISPT_INC4",
                    "*ISPT_INC5",
                    "*ISPT_INC6",
                    "*ISPT_PEN1",
                    "*ISPT_PEN2",
                    "*ISPT_PEN3",
                    "*ISPT_PEN4",
                    "*ISPT_PEN5",
                    "*ISPT_PEN6",
                    "*ISPT_LAST",
                ],
            ],
        },
    ]
    output_files = ["GEOLcomb.csv", "SPTcomb.csv"]
    processor.process(section_configs, output_files)
