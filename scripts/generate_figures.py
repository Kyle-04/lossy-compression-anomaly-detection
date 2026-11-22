from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "results" / "kpi"
FIGURE_ROOT = PROJECT_ROOT / "results" / "figures"

METHODS = ["paa", "pla", "dwt", "dct"]
RATIOS = [2, 4, *range(8, 101, 4)]
SELECTED_RATIOS = [2, 4, 8, 16, 32, 64, 100]

METHOD_LABELS = {
    "paa": "PAA",
    "pla": "PLA",
    "dwt": "DWT",
    "dct": "DCT",
}

METHOD_COLORS = {
    "paa": "#4C78A8",
    "pla": "#F58518",
    "dwt": "#54A24B",
    "dct": "#E45756",
}

SUBDIRS = {
    "primary": FIGURE_ROOT / "01_primary_results",
    "comparison": FIGURE_ROOT / "02_method_comparisons",
    "fidelity": FIGURE_ROOT / "03_fidelity",
    "distribution": FIGURE_ROOT / "04_distributions",
    "per_kpi": FIGURE_ROOT / "05_per_kpi",
    "training": FIGURE_ROOT / "06_training_diagnostics",
    "presentation": FIGURE_ROOT / "07_presentation",
    "tables": FIGURE_ROOT / "tables",
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg"],
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
    )

    return parser.parse_args()


def load_json(path):
    with open(path, "r") as file:
        return json.load(file)


def eligible_kpis():
    path = RESULT_ROOT / "baseline" / "baseline_summary.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}"
        )

    frame = pd.read_csv(path)

    if "analysis_eligible" not in frame.columns:
        raise ValueError(
            "baseline_summary.csv does not contain analysis_eligible"
        )

    mask = (
        frame["analysis_eligible"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    eligible = frame.loc[
        mask,
        ["kpi_id", "file_name"],
    ].copy()

    eligible["kpi_id"] = eligible["kpi_id"].astype(str)
    eligible["file_name"] = eligible["file_name"].astype(str)

    return eligible


def baseline_path(file_name):
    stem = Path(file_name).stem

    return (
        RESULT_ROOT
        / "baseline"
        / stem
        / "metrics.json"
    )


def compression_path(
    method,
    file_name,
    ratio,
):
    stem = Path(file_name).stem

    return (
        RESULT_ROOT
        / "compression"
        / method
        / stem
        / f"{method}_{ratio}x"
        / "metrics.json"
    )


def raw_row(
    kpi_id,
    file_name,
    metrics,
):
    return {
        "kpi_id": kpi_id,
        "file_name": file_name,
        "compression_method": "raw",
        "target_ratio": 1,
        "condition": "raw_1x",
        "train_effective_ratio": 1.0,
        "test_effective_ratio": 1.0,
        "train_reconstruction_mae": 0.0,
        "train_reconstruction_rmse": 0.0,
        "train_reconstruction_normalized_mae": 0.0,
        "train_reconstruction_normalized_rmse": 0.0,
        "test_reconstruction_mae": 0.0,
        "test_reconstruction_rmse": 0.0,
        "test_reconstruction_normalized_mae": 0.0,
        "test_reconstruction_normalized_rmse": 0.0,
        **metrics,
    }


def build_master_results():
    eligible = eligible_kpis()
    rows = []
    missing = []

    for _, kpi in eligible.iterrows():
        kpi_id = str(kpi["kpi_id"])
        file_name = str(kpi["file_name"])

        base_path = baseline_path(file_name)

        if not base_path.exists():
            missing.append(
                {
                    "kpi_id": kpi_id,
                    "method": "raw",
                    "ratio": 1,
                    "expected_path": str(base_path),
                }
            )
            continue

        baseline = load_json(base_path)

        rows.append(
            raw_row(
                kpi_id,
                file_name,
                baseline,
            )
        )

        for method in METHODS:
            for ratio in RATIOS:
                path = compression_path(
                    method,
                    file_name,
                    ratio,
                )

                if not path.exists():
                    missing.append(
                        {
                            "kpi_id": kpi_id,
                            "method": method,
                            "ratio": ratio,
                            "expected_path": str(path),
                        }
                    )
                    continue

                metrics = load_json(path)

                rows.append(
                    {
                        "kpi_id": kpi_id,
                        "file_name": file_name,
                        "compression_method": method,
                        "target_ratio": ratio,
                        "condition": f"{method}_{ratio}x",
                        **metrics,
                    }
                )

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise ValueError(
            "No experiment results were found"
        )

    baselines = (
        frame.loc[
            frame["compression_method"] == "raw",
            [
                "kpi_id",
                "pr_auc",
                "roc_auc",
                "raw_best_f1",
                "raw_precision",
                "raw_recall",
            ],
        ]
        .rename(
            columns={
                "pr_auc": "baseline_pr_auc",
                "roc_auc": "baseline_roc_auc",
                "raw_best_f1": "baseline_raw_best_f1",
                "raw_precision": "baseline_raw_precision",
                "raw_recall": "baseline_raw_recall",
            }
        )
    )

    frame = frame.merge(
        baselines,
        on="kpi_id",
        how="left",
    )

    frame["delta_pr_auc"] = (
        frame["pr_auc"]
        - frame["baseline_pr_auc"]
    )

    frame["delta_roc_auc"] = (
        frame["roc_auc"]
        - frame["baseline_roc_auc"]
    )

    frame["delta_raw_best_f1"] = (
        frame["raw_best_f1"]
        - frame["baseline_raw_best_f1"]
    )

    frame["delta_precision"] = (
        frame["raw_precision"]
        - frame["baseline_raw_precision"]
    )

    frame["delta_recall"] = (
        frame["raw_recall"]
        - frame["baseline_raw_recall"]
    )

    if "degenerate_scores" not in frame.columns:
        frame["degenerate_scores"] = False

    frame["degenerate_scores"] = (
        frame["degenerate_scores"]
        .fillna(False)
        .astype(bool)
    )

    missing_frame = pd.DataFrame(missing)

    return frame, missing_frame


def aggregate_results(frame):
    compressed = frame.loc[
        frame["compression_method"].isin(METHODS)
    ].copy()

    rows = []

    for (
        method,
        ratio,
    ), group in compressed.groupby(
        [
            "compression_method",
            "target_ratio",
        ]
    ):
        n = len(group)

        rows.append(
            {
                "compression_method": method,
                "target_ratio": int(ratio),
                "kpi_count": n,
                "mean_effective_ratio": group["test_effective_ratio"].mean(),
                "mean_pr_auc": group["pr_auc"].mean(),
                "std_pr_auc": group["pr_auc"].std(),
                "median_pr_auc": group["pr_auc"].median(),
                "mean_delta_pr_auc": group["delta_pr_auc"].mean(),
                "std_delta_pr_auc": group["delta_pr_auc"].std(),
                "median_delta_pr_auc": group["delta_pr_auc"].median(),
                "mean_roc_auc": group["roc_auc"].mean(),
                "std_roc_auc": group["roc_auc"].std(),
                "median_roc_auc": group["roc_auc"].median(),
                "mean_delta_roc_auc": group["delta_roc_auc"].mean(),
                "mean_raw_best_f1": group["raw_best_f1"].mean(),
                "std_raw_best_f1": group["raw_best_f1"].std(),
                "median_raw_best_f1": group["raw_best_f1"].median(),
                "mean_delta_raw_best_f1": group["delta_raw_best_f1"].mean(),
                "mean_precision": group["raw_precision"].mean(),
                "mean_recall": group["raw_recall"].mean(),
                "mean_point_adjusted_f1": group["point_adjusted_f1"].mean(),
                "mean_test_normalized_mae": group[
                    "test_reconstruction_normalized_mae"
                ].mean(),
                "mean_test_normalized_rmse": group[
                    "test_reconstruction_normalized_rmse"
                ].mean(),
                "mean_runtime_seconds": group["runtime_seconds"].mean(),
                "median_runtime_seconds": group["runtime_seconds"].median(),
                "mean_best_epoch": group["best_epoch"].mean(),
                "median_best_epoch": group["best_epoch"].median(),
                "degenerate_count": int(
                    group["degenerate_scores"].sum()
                ),
                "fraction_pr_auc_improved": float(
                    (group["delta_pr_auc"] > 0).mean()
                ),
                "fraction_f1_improved": float(
                    (
                        group["delta_raw_best_f1"]
                        > 0
                    ).mean()
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "compression_method",
                "target_ratio",
            ]
        )
        .reset_index(drop=True)
    )


def ensure_directories():
    for path in SUBDIRS.values():
        path.mkdir(
            parents=True,
            exist_ok=True,
        )


def save_figure(
    fig,
    directory,
    name,
    formats,
    dpi,
):
    fig.tight_layout()

    for fmt in formats:
        fig.savefig(
            directory / f"{name}.{fmt}",
            dpi=dpi,
            bbox_inches="tight",
        )

    plt.close(fig)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="y",
        alpha=0.2,
    )


def add_zero_line(ax):
    ax.axhline(
        0,
        color="black",
        linewidth=1,
        alpha=0.7,
    )


def line_by_method(
    aggregate,
    column,
    ylabel,
    title,
    directory,
    name,
    formats,
    dpi,
    baseline=None,
    zero_line=False,
):
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ].sort_values("target_ratio")

        ax.plot(
            group["target_ratio"],
            group[column],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    if baseline is not None:
        ax.axhline(
            baseline,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Raw baseline",
        )

    if zero_line:
        add_zero_line(ax)

    ax.set_xlabel("Target compression ratio")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        directory,
        name,
        formats,
        dpi,
    )


def primary_figures(
    frame,
    aggregate,
    formats,
    dpi,
):
    raw = frame.loc[
        frame["compression_method"] == "raw"
    ]

    line_by_method(
        aggregate,
        "mean_pr_auc",
        "Mean PR-AUC",
        "PR-AUC vs Compression Ratio",
        SUBDIRS["primary"],
        "pr_auc_vs_ratio",
        formats,
        dpi,
        baseline=raw["pr_auc"].mean(),
    )

    line_by_method(
        aggregate,
        "mean_delta_pr_auc",
        "Mean ΔPR-AUC",
        "Change in PR-AUC Relative to Raw Baseline",
        SUBDIRS["primary"],
        "delta_pr_auc_vs_ratio",
        formats,
        dpi,
        zero_line=True,
    )

    line_by_method(
        aggregate,
        "median_delta_pr_auc",
        "Median ΔPR-AUC",
        "Median Change in PR-AUC Relative to Raw Baseline",
        SUBDIRS["primary"],
        "median_delta_pr_auc_vs_ratio",
        formats,
        dpi,
        zero_line=True,
    )

    line_by_method(
        aggregate,
        "mean_roc_auc",
        "Mean ROC-AUC",
        "ROC-AUC vs Compression Ratio",
        SUBDIRS["primary"],
        "roc_auc_vs_ratio",
        formats,
        dpi,
        baseline=raw["roc_auc"].mean(),
    )

    line_by_method(
        aggregate,
        "mean_delta_roc_auc",
        "Mean ΔROC-AUC",
        "Change in ROC-AUC Relative to Raw Baseline",
        SUBDIRS["primary"],
        "delta_roc_auc_vs_ratio",
        formats,
        dpi,
        zero_line=True,
    )

    line_by_method(
        aggregate,
        "mean_raw_best_f1",
        "Mean Best F1",
        "Best F1 vs Compression Ratio",
        SUBDIRS["primary"],
        "f1_vs_ratio",
        formats,
        dpi,
        baseline=raw["raw_best_f1"].mean(),
    )

    line_by_method(
        aggregate,
        "mean_delta_raw_best_f1",
        "Mean ΔF1",
        "Change in Best F1 Relative to Raw Baseline",
        SUBDIRS["primary"],
        "delta_f1_vs_ratio",
        formats,
        dpi,
        zero_line=True,
    )

    line_by_method(
        aggregate,
        "mean_precision",
        "Mean Precision",
        "Precision vs Compression Ratio",
        SUBDIRS["primary"],
        "precision_vs_ratio",
        formats,
        dpi,
        baseline=raw["raw_precision"].mean(),
    )

    line_by_method(
        aggregate,
        "mean_recall",
        "Mean Recall",
        "Recall vs Compression Ratio",
        SUBDIRS["primary"],
        "recall_vs_ratio",
        formats,
        dpi,
        baseline=raw["raw_recall"].mean(),
    )

    line_by_method(
        aggregate,
        "mean_point_adjusted_f1",
        "Mean Point-Adjusted F1",
        "Point-Adjusted F1 vs Compression Ratio",
        SUBDIRS["primary"],
        "point_adjusted_f1_vs_ratio",
        formats,
        dpi,
        baseline=raw[
            "point_adjusted_f1"
        ].mean(),
    )


def fidelity_figures(
    frame,
    aggregate,
    formats,
    dpi,
):
    line_by_method(
        aggregate,
        "mean_test_normalized_rmse",
        "Mean normalized RMSE",
        "Reconstruction Error vs Compression Ratio",
        SUBDIRS["fidelity"],
        "normalized_rmse_vs_ratio",
        formats,
        dpi,
    )

    line_by_method(
        aggregate,
        "mean_test_normalized_mae",
        "Mean normalized MAE",
        "Normalized MAE vs Compression Ratio",
        SUBDIRS["fidelity"],
        "normalized_mae_vs_ratio",
        formats,
        dpi,
    )

    compressed = frame.loc[
        frame["compression_method"].isin(METHODS)
    ].copy()

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for method in METHODS:
        group = compressed.loc[
            compressed[
                "compression_method"
            ] == method
        ]

        ax.scatter(
            group[
                "test_reconstruction_normalized_rmse"
            ],
            group["delta_pr_auc"],
            s=16,
            alpha=0.35,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    add_zero_line(ax)
    ax.set_xlabel("Normalized reconstruction RMSE")
    ax.set_ylabel("ΔPR-AUC")
    ax.set_title(
        "Reconstruction Fidelity vs Detection Performance"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["fidelity"],
        "normalized_rmse_vs_delta_pr_auc_all_methods",
        formats,
        dpi,
    )

    for method in METHODS:
        group = compressed.loc[
            compressed[
                "compression_method"
            ] == method
        ].copy()

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        scatter = ax.scatter(
            group[
                "test_reconstruction_normalized_rmse"
            ],
            group["delta_pr_auc"],
            c=group["target_ratio"],
            s=22,
            alpha=0.55,
        )

        add_zero_line(ax)
        ax.set_xlabel(
            "Normalized reconstruction RMSE"
        )
        ax.set_ylabel("ΔPR-AUC")
        ax.set_title(
            f"{METHOD_LABELS[method]}: Fidelity vs Detection Performance"
        )
        fig.colorbar(
            scatter,
            ax=ax,
            label="Compression ratio",
        )
        clean_axes(ax)

        save_figure(
            fig,
            SUBDIRS["fidelity"],
            f"{method}_normalized_rmse_vs_delta_pr_auc",
            formats,
            dpi,
        )

    correlation_rows = []

    for method in METHODS:
        group = compressed.loc[
            compressed[
                "compression_method"
            ] == method
        ]

        correlation_rows.append(
            {
                "method": method,
                "rmse_vs_delta_pr_auc_spearman": group[
                    [
                        "test_reconstruction_normalized_rmse",
                        "delta_pr_auc",
                    ]
                ].corr(
                    method="spearman"
                ).iloc[0, 1],
                "ratio_vs_delta_pr_auc_spearman": group[
                    [
                        "target_ratio",
                        "delta_pr_auc",
                    ]
                ].corr(
                    method="spearman"
                ).iloc[0, 1],
                "ratio_vs_rmse_spearman": group[
                    [
                        "target_ratio",
                        "test_reconstruction_normalized_rmse",
                    ]
                ].corr(
                    method="spearman"
                ).iloc[0, 1],
            }
        )

    correlations = pd.DataFrame(
        correlation_rows
    )

    correlations.to_csv(
        SUBDIRS["tables"]
        / "correlations_by_method.csv",
        index=False,
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    x = np.arange(
        len(METHODS)
    )

    values = [
        correlations.loc[
            correlations["method"] == method,
            "rmse_vs_delta_pr_auc_spearman",
        ].iloc[0]
        for method in METHODS
    ]

    ax.bar(
        x,
        values,
        color=[
            METHOD_COLORS[method]
            for method in METHODS
        ],
    )

    ax.set_xticks(
        x,
        [
            METHOD_LABELS[method]
            for method in METHODS
        ],
    )
    ax.set_ylabel("Spearman correlation")
    ax.set_title(
        "Normalized RMSE vs ΔPR-AUC Correlation"
    )
    add_zero_line(ax)
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["fidelity"],
        "rmse_delta_pr_auc_spearman_by_method",
        formats,
        dpi,
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ]

        ax.plot(
            group["target_ratio"],
            group["mean_effective_ratio"],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.plot(
        RATIOS,
        RATIOS,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Ideal target = effective",
    )

    ax.set_xlabel("Target compression ratio")
    ax.set_ylabel("Mean effective compression ratio")
    ax.set_title(
        "Target vs Effective Compression Ratio"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["fidelity"],
        "target_vs_effective_ratio",
        formats,
        dpi,
    )


def heatmap(
    matrix,
    row_labels,
    col_labels,
    title,
    colorbar_label,
    directory,
    name,
    formats,
    dpi,
    cmap="coolwarm",
    center_zero=False,
):
    fig_width = max(
        10,
        len(col_labels) * 0.42,
    )

    fig_height = max(
        4,
        len(row_labels) * 0.42,
    )

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    if center_zero:
        limit = np.nanmax(
            np.abs(matrix)
        )

        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
        )
    else:
        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap=cmap,
        )

    ax.set_xticks(
        np.arange(
            len(col_labels)
        ),
        col_labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        np.arange(
            len(row_labels)
        ),
        row_labels,
    )

    ax.set_title(title)
    ax.set_xlabel("Compression ratio")
    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label,
    )

    save_figure(
        fig,
        directory,
        name,
        formats,
        dpi,
    )


def comparison_figures(
    frame,
    aggregate,
    formats,
    dpi,
):
    pivot = aggregate.pivot(
        index="compression_method",
        columns="target_ratio",
        values="mean_delta_pr_auc",
    ).reindex(
        METHODS
    )

    heatmap(
        pivot.to_numpy(),
        [
            METHOD_LABELS[m]
            for m in pivot.index
        ],
        pivot.columns.astype(int).tolist(),
        "Mean ΔPR-AUC by Method and Compression Ratio",
        "Mean ΔPR-AUC",
        SUBDIRS["comparison"],
        "heatmap_mean_delta_pr_auc",
        formats,
        dpi,
        center_zero=True,
    )

    pivot = aggregate.pivot(
        index="compression_method",
        columns="target_ratio",
        values="mean_pr_auc",
    ).reindex(
        METHODS
    )

    heatmap(
        pivot.to_numpy(),
        [
            METHOD_LABELS[m]
            for m in pivot.index
        ],
        pivot.columns.astype(int).tolist(),
        "Mean PR-AUC by Method and Compression Ratio",
        "Mean PR-AUC",
        SUBDIRS["comparison"],
        "heatmap_mean_pr_auc",
        formats,
        dpi,
        cmap="viridis",
    )

    pivot = aggregate.pivot(
        index="compression_method",
        columns="target_ratio",
        values="mean_delta_raw_best_f1",
    ).reindex(
        METHODS
    )

    heatmap(
        pivot.to_numpy(),
        [
            METHOD_LABELS[m]
            for m in pivot.index
        ],
        pivot.columns.astype(int).tolist(),
        "Mean ΔF1 by Method and Compression Ratio",
        "Mean ΔF1",
        SUBDIRS["comparison"],
        "heatmap_mean_delta_f1",
        formats,
        dpi,
        center_zero=True,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ]

        ax.plot(
            group["target_ratio"],
            group["fraction_pr_auc_improved"],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.axhline(
        0.5,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.6,
    )
    ax.set_xlabel("Compression ratio")
    ax.set_ylabel(
        "Fraction of KPIs with PR-AUC improvement"
    )
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(
        "Share of KPIs Improved Relative to Raw Baseline"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["comparison"],
        "fraction_kpis_pr_auc_improved",
        formats,
        dpi,
    )

    winners = (
        aggregate.loc[
            aggregate.groupby(
                "target_ratio"
            )["mean_delta_pr_auc"].idxmax()
        ]["compression_method"]
        .value_counts()
        .reindex(
            METHODS,
            fill_value=0,
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        [
            METHOD_LABELS[m]
            for m in METHODS
        ],
        winners.values,
        color=[
            METHOD_COLORS[m]
            for m in METHODS
        ],
    )

    ax.set_ylabel(
        "Number of compression ratios won"
    )
    ax.set_title(
        "Method Wins by Mean ΔPR-AUC"
    )
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["comparison"],
        "method_wins_by_ratio",
        formats,
        dpi,
    )

    best_rows = (
        aggregate.loc[
            aggregate.groupby(
                "compression_method"
            )["mean_delta_pr_auc"].idxmax()
        ]
        .copy()
        .sort_values(
            "mean_delta_pr_auc",
            ascending=False,
        )
    )

    best_rows.to_csv(
        SUBDIRS["tables"]
        / "best_ratio_by_method.csv",
        index=False,
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    labels = [
        f"{METHOD_LABELS[row.compression_method]}\n{int(row.target_ratio)}×"
        for row in best_rows.itertuples()
    ]

    ax.bar(
        labels,
        best_rows["mean_delta_pr_auc"],
        color=[
            METHOD_COLORS[m]
            for m in best_rows[
                "compression_method"
            ]
        ],
    )

    add_zero_line(ax)
    ax.set_ylabel("Best mean ΔPR-AUC")
    ax.set_title(
        "Best Observed Compression Ratio for Each Method"
    )
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["comparison"],
        "best_ratio_by_method",
        formats,
        dpi,
    )


def distribution_figures(
    frame,
    formats,
    dpi,
):
    raw = frame.loc[
        frame["compression_method"] == "raw"
    ]

    metrics = [
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
        ("raw_best_f1", "Best F1"),
    ]

    for column, label in metrics:
        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.hist(
            raw[column].dropna(),
            bins=10,
            edgecolor="black",
            alpha=0.75,
        )

        ax.axvline(
            raw[column].mean(),
            color="black",
            linestyle="--",
            label=f"Mean = {raw[column].mean():.3f}",
        )

        ax.set_xlabel(label)
        ax.set_ylabel("KPI count")
        ax.set_title(
            f"Raw Baseline {label} Distribution"
        )
        ax.legend()
        clean_axes(ax)

        save_figure(
            fig,
            SUBDIRS["distribution"],
            f"raw_{column}_distribution",
            formats,
            dpi,
        )

    compressed = frame.loc[
        frame["compression_method"].isin(
            METHODS
        )
    ].copy()

    for ratio in SELECTED_RATIOS:
        ratio_frame = compressed.loc[
            compressed[
                "target_ratio"
            ] == ratio
        ]

        if ratio_frame.empty:
            continue

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        data = [
            ratio_frame.loc[
                ratio_frame[
                    "compression_method"
                ] == method,
                "delta_pr_auc",
            ].dropna().to_numpy()
            for method in METHODS
        ]

        ax.boxplot(
            data,
            tick_labels=[
                METHOD_LABELS[m]
                for m in METHODS
            ],
            showmeans=True,
        )

        add_zero_line(ax)
        ax.set_ylabel("ΔPR-AUC")
        ax.set_title(
            f"PR-AUC Change Distribution at {ratio}× Compression"
        )
        clean_axes(ax)

        save_figure(
            fig,
            SUBDIRS["distribution"],
            f"delta_pr_auc_boxplot_{ratio}x",
            formats,
            dpi,
        )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    data = [
        compressed.loc[
            compressed[
                "compression_method"
            ] == method,
            "delta_pr_auc",
        ].dropna().to_numpy()
        for method in METHODS
    ]

    ax.boxplot(
        data,
        tick_labels=[
            METHOD_LABELS[m]
            for m in METHODS
        ],
        showmeans=True,
    )

    add_zero_line(ax)
    ax.set_ylabel("ΔPR-AUC")
    ax.set_title(
        "Overall PR-AUC Change Distribution Across All Ratios"
    )
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["distribution"],
        "delta_pr_auc_all_ratios_boxplot",
        formats,
        dpi,
    )


def per_kpi_figures(
    frame,
    formats,
    dpi,
):
    compressed = frame.loc[
        frame["compression_method"].isin(
            METHODS
        )
    ].copy()

    raw = frame.loc[
        frame["compression_method"] == "raw"
    ][
        [
            "kpi_id",
            "pr_auc",
            "roc_auc",
            "raw_best_f1",
        ]
    ].rename(
        columns={
            "pr_auc": "baseline_pr_auc_local",
            "roc_auc": "baseline_roc_auc_local",
            "raw_best_f1": "baseline_f1_local",
        }
    )

    for method in METHODS:
        method_frame = compressed.loc[
            compressed[
                "compression_method"
            ] == method
        ].copy()

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        for _, group in method_frame.groupby(
            "kpi_id"
        ):
            group = group.sort_values(
                "target_ratio"
            )

            ax.plot(
                group["target_ratio"],
                group["delta_pr_auc"],
                linewidth=0.9,
                alpha=0.45,
            )

        mean_group = (
            method_frame.groupby(
                "target_ratio",
                as_index=False,
            )["delta_pr_auc"]
            .mean()
            .sort_values(
                "target_ratio"
            )
        )

        ax.plot(
            mean_group["target_ratio"],
            mean_group["delta_pr_auc"],
            color="black",
            linewidth=2.7,
            label="Mean",
        )

        add_zero_line(ax)
        ax.set_xlabel("Compression ratio")
        ax.set_ylabel("ΔPR-AUC")
        ax.set_title(
            f"{METHOD_LABELS[method]}: Per-KPI PR-AUC Change"
        )
        ax.legend()
        clean_axes(ax)

        save_figure(
            fig,
            SUBDIRS["per_kpi"],
            f"{method}_per_kpi_delta_pr_auc_spaghetti",
            formats,
            dpi,
        )

        pivot = method_frame.pivot(
            index="kpi_id",
            columns="target_ratio",
            values="delta_pr_auc",
        ).sort_index()

        heatmap(
            pivot.to_numpy(),
            [
                str(kpi)[:8]
                for kpi in pivot.index
            ],
            pivot.columns.astype(int).tolist(),
            f"{METHOD_LABELS[method]}: Per-KPI ΔPR-AUC",
            "ΔPR-AUC",
            SUBDIRS["per_kpi"],
            f"{method}_per_kpi_delta_pr_auc_heatmap",
            formats,
            dpi,
            center_zero=True,
        )

    sensitivity = (
        compressed.groupby(
            [
                "kpi_id",
                "compression_method",
            ],
            as_index=False,
        )
        .agg(
            mean_delta_pr_auc=(
                "delta_pr_auc",
                "mean",
            ),
            worst_delta_pr_auc=(
                "delta_pr_auc",
                "min",
            ),
            best_delta_pr_auc=(
                "delta_pr_auc",
                "max",
            ),
        )
    )

    sensitivity.to_csv(
        SUBDIRS["tables"]
        / "per_kpi_method_sensitivity.csv",
        index=False,
    )

    overall_sensitivity = (
        compressed.groupby(
            "kpi_id",
            as_index=False,
        )
        .agg(
            mean_delta_pr_auc=(
                "delta_pr_auc",
                "mean",
            ),
            worst_delta_pr_auc=(
                "delta_pr_auc",
                "min",
            ),
        )
        .merge(
            raw,
            on="kpi_id",
            how="left",
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.scatter(
        overall_sensitivity[
            "baseline_pr_auc_local"
        ],
        overall_sensitivity[
            "mean_delta_pr_auc"
        ],
        s=45,
        alpha=0.75,
    )

    add_zero_line(ax)
    ax.set_xlabel("Raw baseline PR-AUC")
    ax.set_ylabel(
        "Mean ΔPR-AUC across compressed conditions"
    )
    ax.set_title(
        "Baseline Detectability vs Compression Sensitivity"
    )
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["per_kpi"],
        "baseline_pr_auc_vs_mean_compression_effect",
        formats,
        dpi,
    )

    ranked = overall_sensitivity.sort_values(
        "mean_delta_pr_auc"
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(
        [
            str(kpi)[:8]
            for kpi in ranked[
                "kpi_id"
            ]
        ],
        ranked["mean_delta_pr_auc"],
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )
    ax.set_xlabel(
        "Mean ΔPR-AUC across all methods and ratios"
    )
    ax.set_ylabel("KPI")
    ax.set_title(
        "KPI Compression Sensitivity Ranking"
    )

    save_figure(
        fig,
        SUBDIRS["per_kpi"],
        "kpi_sensitivity_ranking",
        formats,
        dpi,
    )


def training_figures(
    frame,
    aggregate,
    formats,
    dpi,
):
    line_by_method(
        aggregate,
        "mean_runtime_seconds",
        "Mean runtime per condition (seconds)",
        "Training Runtime vs Compression Ratio",
        SUBDIRS["training"],
        "runtime_vs_ratio",
        formats,
        dpi,
    )

    line_by_method(
        aggregate,
        "mean_best_epoch",
        "Mean best epoch",
        "Best Epoch vs Compression Ratio",
        SUBDIRS["training"],
        "best_epoch_vs_ratio",
        formats,
        dpi,
    )

    compressed = frame.loc[
        frame["compression_method"].isin(
            METHODS
        )
    ].copy()

    max_epoch_fraction = (
        compressed.assign(
            hit_max_epoch=(
                compressed["best_epoch"]
                >= 200
            )
        )
        .groupby(
            [
                "compression_method",
                "target_ratio",
            ],
            as_index=False,
        )["hit_max_epoch"]
        .mean()
        .rename(
            columns={
                "hit_max_epoch": "fraction"
            }
        )
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for method in METHODS:
        group = max_epoch_fraction.loc[
            max_epoch_fraction[
                "compression_method"
            ] == method
        ]

        ax.plot(
            group["target_ratio"],
            group["fraction"],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.set_xlabel("Compression ratio")
    ax.set_ylabel(
        "Fraction of runs with best epoch = 200"
    )
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(
        "Maximum-Epoch Frequency"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["training"],
        "max_epoch_fraction_vs_ratio",
        formats,
        dpi,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ]

        ax.plot(
            group["target_ratio"],
            group["degenerate_count"],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.set_xlabel("Compression ratio")
    ax.set_ylabel(
        "Degenerate-score runs"
    )
    ax.set_title(
        "Degenerate Detector Outputs by Compression Ratio"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["training"],
        "degenerate_score_count_vs_ratio",
        formats,
        dpi,
    )

    runtime_by_method = (
        compressed.groupby(
            "compression_method"
        )["runtime_seconds"]
        .sum()
        .reindex(METHODS)
        / 3600
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        [
            METHOD_LABELS[m]
            for m in METHODS
        ],
        runtime_by_method.values,
        color=[
            METHOD_COLORS[m]
            for m in METHODS
        ],
    )

    ax.set_ylabel("Total recorded runtime (hours)")
    ax.set_title(
        "Total Experimental Runtime by Compression Method"
    )
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["training"],
        "total_runtime_by_method",
        formats,
        dpi,
    )


def presentation_figures(
    frame,
    aggregate,
    formats,
    dpi,
):
    raw = frame.loc[
        frame["compression_method"] == "raw"
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    panels = [
        (
            "mean_delta_pr_auc",
            "Mean ΔPR-AUC",
            "Detection Performance",
            True,
        ),
        (
            "mean_test_normalized_rmse",
            "Mean normalized RMSE",
            "Reconstruction Error",
            False,
        ),
        (
            "mean_delta_raw_best_f1",
            "Mean ΔF1",
            "F1 Change",
            True,
        ),
        (
            "fraction_pr_auc_improved",
            "Fraction improved",
            "KPIs Improved vs Raw",
            False,
        ),
    ]

    for ax, (
        column,
        ylabel,
        title,
        zero,
    ) in zip(
        axes.ravel(),
        panels,
    ):
        for method in METHODS:
            group = aggregate.loc[
                aggregate[
                    "compression_method"
                ] == method
            ]

            ax.plot(
                group["target_ratio"],
                group[column],
                linewidth=2,
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
            )

        if zero:
            ax.axhline(
                0,
                color="black",
                linewidth=1,
            )

        ax.set_xlabel("Compression ratio")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        clean_axes(ax)

    axes[0, 0].legend(
        ncol=4,
        loc="best",
    )

    fig.suptitle(
        "Lossy Compression Effects on KPI Anomaly Detection",
        fontsize=16,
    )

    save_figure(
        fig,
        SUBDIRS["presentation"],
        "experiment_overview_4panel",
        formats,
        dpi,
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ]

        mean = group["mean_delta_pr_auc"]
        std = group["std_delta_pr_auc"]
        n = group["kpi_count"].clip(lower=1)
        ci = 1.96 * std / np.sqrt(n)

        ax.plot(
            group["target_ratio"],
            mean,
            linewidth=2.4,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

        ax.fill_between(
            group["target_ratio"],
            mean - ci,
            mean + ci,
            alpha=0.15,
            color=METHOD_COLORS[method],
        )

    add_zero_line(ax)
    ax.set_xlabel("Compression ratio")
    ax.set_ylabel("Mean ΔPR-AUC")
    ax.set_title(
        "Primary Result: PR-AUC Change with 95% Confidence Bands"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["presentation"],
        "primary_delta_pr_auc_with_ci",
        formats,
        dpi,
    )

    selected = aggregate.loc[
        aggregate["target_ratio"].isin(
            [2, 8, 32, 64, 100]
        )
    ].copy()

    pivot = selected.pivot(
        index="compression_method",
        columns="target_ratio",
        values="mean_delta_pr_auc",
    ).reindex(METHODS)

    heatmap(
        pivot.to_numpy(),
        [
            METHOD_LABELS[m]
            for m in pivot.index
        ],
        pivot.columns.astype(int).tolist(),
        "Selected Compression Ratios: Mean ΔPR-AUC",
        "Mean ΔPR-AUC",
        SUBDIRS["presentation"],
        "selected_ratio_delta_pr_auc_heatmap",
        formats,
        dpi,
        center_zero=True,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    baseline = raw["pr_auc"].mean()

    for method in METHODS:
        group = aggregate.loc[
            aggregate[
                "compression_method"
            ] == method
        ]

        ax.plot(
            group["target_ratio"],
            group["mean_pr_auc"],
            linewidth=2.2,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.axhline(
        baseline,
        color="black",
        linestyle="--",
        linewidth=1.4,
        label=f"Raw mean = {baseline:.3f}",
    )

    ax.set_xlabel("Compression ratio")
    ax.set_ylabel("Mean PR-AUC")
    ax.set_title(
        "Anomaly Detection Performance Under Compression"
    )
    ax.legend()
    clean_axes(ax)

    save_figure(
        fig,
        SUBDIRS["presentation"],
        "mean_pr_auc_presentation",
        formats,
        dpi,
    )


def write_tables(
    frame,
    aggregate,
    missing,
):
    frame.to_csv(
        SUBDIRS["tables"]
        / "all_kpi_results_rebuilt.csv",
        index=False,
    )

    aggregate.to_csv(
        SUBDIRS["tables"]
        / "aggregate_by_method_ratio_rebuilt.csv",
        index=False,
    )

    missing.to_csv(
        SUBDIRS["tables"]
        / "missing_conditions.csv",
        index=False,
    )

    expected_compressed = (
        len(eligible_kpis())
        * len(METHODS)
        * len(RATIOS)
    )

    compressed = frame.loc[
        frame["compression_method"].isin(
            METHODS
        )
    ]

    completeness = pd.DataFrame(
        [
            {
                "eligible_kpis": len(
                    eligible_kpis()
                ),
                "methods": len(METHODS),
                "ratios_per_method": len(RATIOS),
                "expected_compressed_conditions": expected_compressed,
                "observed_compressed_conditions": len(
                    compressed
                ),
                "missing_conditions": len(
                    missing.loc[
                        missing["method"] != "raw"
                    ]
                    if not missing.empty
                    else []
                ),
                "duplicate_conditions": int(
                    compressed.duplicated(
                        [
                            "kpi_id",
                            "compression_method",
                            "target_ratio",
                        ]
                    ).sum()
                ),
            }
        ]
    )

    completeness.to_csv(
        SUBDIRS["tables"]
        / "experiment_completeness.csv",
        index=False,
    )

    method_summary = (
        compressed.groupby(
            "compression_method"
        )
        .agg(
            mean_delta_pr_auc=(
                "delta_pr_auc",
                "mean",
            ),
            median_delta_pr_auc=(
                "delta_pr_auc",
                "median",
            ),
            mean_delta_roc_auc=(
                "delta_roc_auc",
                "mean",
            ),
            mean_delta_f1=(
                "delta_raw_best_f1",
                "mean",
            ),
            mean_normalized_rmse=(
                "test_reconstruction_normalized_rmse",
                "mean",
            ),
            degenerate_runs=(
                "degenerate_scores",
                "sum",
            ),
        )
        .reset_index()
    )

    method_summary.to_csv(
        SUBDIRS["tables"]
        / "method_summary.csv",
        index=False,
    )


def print_summary(
    frame,
    aggregate,
    missing,
):
    eligible_count = len(
        eligible_kpis()
    )

    expected = (
        eligible_count
        * len(METHODS)
        * len(RATIOS)
    )

    observed = len(
        frame.loc[
            frame[
                "compression_method"
            ].isin(METHODS)
        ]
    )

    print()
    print("========================================")
    print("FIGURE GENERATION COMPLETE")
    print("========================================")
    print(
        f"Eligible KPIs: {eligible_count}"
    )
    print(
        f"Expected compressed conditions: {expected}"
    )
    print(
        f"Observed compressed conditions: {observed}"
    )
    print(
        f"Missing conditions: {max(expected - observed, 0)}"
    )
    print(
        f"Figures directory: {FIGURE_ROOT}"
    )

    if observed != expected:
        print()
        print(
            "WARNING: experiment grid is incomplete."
        )
        print(
            "See figures/tables/missing_conditions.csv"
        )

    print()
    print(
        "Best mean ΔPR-AUC condition:"
    )

    best = aggregate.loc[
        aggregate[
            "mean_delta_pr_auc"
        ].idxmax()
    ]

    print(
        f"{METHOD_LABELS[best['compression_method']]} "
        f"{int(best['target_ratio'])}x "
        f"ΔPR-AUC={best['mean_delta_pr_auc']:.4f}"
    )


def main():
    args = parse_args()

    ensure_directories()

    frame, missing = build_master_results()
    aggregate = aggregate_results(
        frame
    )

    write_tables(
        frame,
        aggregate,
        missing,
    )

    primary_figures(
        frame,
        aggregate,
        args.formats,
        args.dpi,
    )

    comparison_figures(
        frame,
        aggregate,
        args.formats,
        args.dpi,
    )

    fidelity_figures(
        frame,
        aggregate,
        args.formats,
        args.dpi,
    )

    distribution_figures(
        frame,
        args.formats,
        args.dpi,
    )

    per_kpi_figures(
        frame,
        args.formats,
        args.dpi,
    )

    training_figures(
        frame,
        aggregate,
        args.formats,
        args.dpi,
    )

    presentation_figures(
        frame,
        aggregate,
        args.formats,
        args.dpi,
    )

    print_summary(
        frame,
        aggregate,
        missing,
    )


if __name__ == "__main__":
    main()
