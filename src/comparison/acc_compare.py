"""Model accuracy and Cohen's kappa comparison by borehole train/test split."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn import neighbors, svm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split


def acc_com_by_bh(
    delta: float,
    csv_path: str | os.PathLike[str],
    models: list[str],
    random_state: int = 40,
    train_size: float = 0.7,
) -> dict[str, dict[str, float]]:
    """Compare accuracy and Cohen's kappa of ML models on borehole-grouped splits."""
    df = pd.read_csv(csv_path)
    lito_points: dict[Any, list[list[float]]] = defaultdict(list)
    for loc_id, easting, northing, gl, depth_top, depth_base, legend_code in zip(
        df["Location ID"],
        df["Easting"],
        df["Northing"],
        df["Ground Level"],
        df["Depth Top"],
        df["Depth Base"],
        df["Legend Code"],
        strict=True,
    ):
        well_x, well_y = easting / delta, northing / delta
        top = gl - depth_top
        base = gl - depth_base
        lito_points[loc_id].append([well_x, well_y, top, legend_code])
        lito_points[loc_id].append([well_x, well_y, base, legend_code])
        lito_length = top - base
        if lito_length < 1:
            lito_points[loc_id].append([well_x, well_y, top - lito_length / 2, legend_code])
        else:
            npoints = int(lito_length)
            for point in range(1, npoints + 1):
                z = top - lito_length * point / (npoints + 1)
                lito_points[loc_id].append([well_x, well_y, z, legend_code])

    bh_ids = list(lito_points.keys())
    train_ids, test_ids = train_test_split(bh_ids, train_size=train_size, random_state=random_state)

    train_rows = [pt for bid in train_ids for pt in lito_points[bid]]
    test_rows = [pt for bid in test_ids for pt in lito_points[bid]]
    train_arr = np.asarray(train_rows, dtype=float)
    test_arr = np.asarray(test_rows, dtype=float)
    x_train, y_train = train_arr[:, :3], train_arr[:, 3]
    x_test, y_test = test_arr[:, :3], test_arr[:, 3]

    classifiers: dict[str, tuple[str, Any]] = {
        "knn": ("KNN", neighbors.KNeighborsClassifier(15, weights="distance")),
        "svm": (
            "SVM",
            svm.SVC(
                kernel="rbf",
                gamma=0.5,
                decision_function_shape="ovo",
                random_state=random_state,
            ),
        ),
        "rf": ("RF", RandomForestClassifier(n_estimators=45, random_state=random_state)),
        "gbc": (
            "GBC",
            GradientBoostingClassifier(n_estimators=440, random_state=random_state),
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for model_name in models:
        if model_name not in classifiers:
            continue
        label, clf = classifiers[model_name]
        clf.fit(x_train, y_train)
        train_pred = clf.predict(x_train)
        test_pred = clf.predict(x_test)
        results[label] = {
            "Train Acc": float(accuracy_score(y_train, train_pred)),
            "Test Acc": float(accuracy_score(y_test, test_pred)),
            "Kappa (Test)": float(cohen_kappa_score(y_test, test_pred)),
        }
    return results


def _format_metric(metrics: dict[str, float], field: str) -> str:
    value = metrics.get(field)
    return f"{value:.3f}" if isinstance(value, (int, float)) else ""


def print_comparison_table(
    results_by_delta: dict[float, dict[str, dict[str, float]]],
    models: list[str],
) -> str:
    """Format and print a Markdown table comparing accuracy and kappa across deltas."""
    headers = (
        ["Delta"]
        + [f"{model} Train Acc" for model in models]
        + [f"{model} Test Acc" for model in models]
        + [f"{model} Kappa (Test)" for model in models]
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for delta, res in results_by_delta.items():
        row = [str(delta)]
        for field in ("Train Acc", "Test Acc", "Kappa (Test)"):
            for model in models:
                key = model.upper()
                row.append(_format_metric(res.get(key, {}), field))
        lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines)
    print(table)
    return table


def main() -> None:
    csv_path = "CentralWater_20211230_comb.csv"
    deltas = [1, 10, 100, 1000, 10000]
    models = ["knn", "svm", "rf", "gbc"]
    results_by_delta = {}
    for delta in deltas:
        results_by_delta[delta] = acc_com_by_bh(delta, csv_path, models)
    print_comparison_table(results_by_delta, models)


if __name__ == "__main__":
    main()
