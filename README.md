# 3D-Geological-Modeling

[![CI](https://github.com/TheMattBin/3D-Geological-Modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/TheMattBin/3D-Geological-Modeling/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

3D geological and geotechnical modeling based on machine learning and geostatistics.

> [!IMPORTANT]
> `arcpy` is not included in project dependencies because it requires a proprietary ArcGIS license. Scripts under `src/arcpy_utils/` are provided as reference utilities only.

## Models

- [x] K-Nearest Neighbors (kNN)
- [x] Support Vector Machine (SVM)
- [x] Random Forest (RF)
- [x] Gradient Boosting Classifier (GBC)
- [x] Fully Connected Neural Network (NN)
- [x] Stacked Ensemble Method
- [x] Indicator Kriging 3D
- [x] Ordinary Kriging 3D

## Getting Started (with `uv`)

This repository uses [`uv`](https://docs.astral.sh/uv/) for fast dependency management and virtual environments.

```bash
# Install dependencies and create .venv
uv sync

# Run tests with coverage
uv run pytest --cov=src

# Run linter and formatter checks
uv run ruff check .
uv run ruff format --check .

# Run 3D voxel modeling CLI
uv run python -m src.modeling.voxel_modeling \
  --csv path/to/boreholes.csv \
  --out output.nc \
  --method knn \
  --dist 100
```

## Directory Structure

```text
3D-Geological-Modeling/
├── .github/
│   ├── workflows/          # CI (lint, test matrix, build) & Release workflows
│   └── dependabot.yml      # Weekly grouped uv & GitHub Actions updates
├── src/
│   ├── borehole/           # AGS parsing, borehole cleansing & geocode classification
│   ├── modeling/           # 3D ML voxel modeling & 3D kriging (random_field/)
│   ├── comparison/         # Accuracy, borehole log & cross-section comparisons
│   ├── utils/              # SPT/CPT combining, land masking & profile visualization
│   └── arcpy_utils/        # ArcGIS Pro / arcpy utility scripts (optional, not in CI)
├── examples/               # Example end-to-end modeling scripts
├── tests/                  # Automated pytest suite
├── pyproject.toml          # Project metadata, dependencies, ruff & pytest config
├── uv.lock                 # Locked dependency graph for reproducible environments
└── README.md
```

## Features

### 3D Modeling
- **Geological modeling**: Unified ML voxel modeling (`KNNVoxelModel`, `RFVoxelModel`, `SVMVoxelModel`, `GBCVoxelModel`, `NNVoxelModel`, `StackedVoxelModel`) with Shannon entropy uncertainty quantification and NetCDF4 export.
- **Geostatistical modeling**: 3D Indicator Kriging (`indicator_kriging_3d`) and 3D Ordinary Kriging (`run_ordinary_kriging_3d`).
- **Domain masking**: Hong Kong seabed and land masking (`model_land_no_`, `model_land_no_SZ`, `model_hide_land`).

### Borehole & Geotechnical Data Processing
- Parse raw AGS files (`AGSProcessor`), standardize geological codes (`process_ags_geology`), and validate borehole depth continuity (`cleanse_borehole_data`).
- Combine SPT, CPT, and shearbox datasets (`GeoDataCombiner`) and split CPT profiles into Excel workbooks (`GeoDataSeparator`).

### Model Comparison & Visualization
- Compare accuracy and Cohen's kappa across models and coordinate scaling factors (`acc_com_by_bh`).
- Extract and plot predicted boreholes and cross-sections (`compare_borehole_logs`, `SectionComparison`).
- Generate borehole lithology and SPT-N depth profile figures (`GeoProfileVisualizer`).
