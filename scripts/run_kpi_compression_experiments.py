from pathlib import Path
import argparse
import gc
import json
import sys

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_kpi_baseline import (
    load_analysis_eligible_kpis,
    run_experiment,
)
from src.compression.dct import DCTCompressor
from src.compression.dwt import DWTCompressor
from src.compression.paa import PAACompressor
from src.compression.pla import PLACompressor


RESULT_ROOT = PROJECT_ROOT / "results" / "kpi"

COMPRESSED_RATIOS = (
    2,
    4,
    *range(8, 101, 4),
)

COMPRESSORS = {
    "paa": PAACompressor,
    "pla": PLACompressor,
    "dwt": DWTCompressor,
    "dct": DCTCompressor,
}


def load_json(path):
    with open(
        path,
        "r",
    ) as file:
        return json.load(
            file
        )


def normalized_error(
    error_value,
    original,
):
    scale = max(
        float(
            np.std(
                np.asarray(
                    original,
                    dtype=np.float64,
                )
            )
        ),
        1e-12,
    )

    return float(
        error_value
        / scale
    )


def compress_series(
    values,
    compressor,
    ratio,
):
    array = np.asarray(
        values,
        dtype=np.float64,
    ).reshape(-1, 1)

    result = compressor.compress_reconstruct(
        array,
        ratio,
    )

    reconstructed = np.asarray(
        result.reconstructed,
        dtype=np.float64,
    )

    if reconstructed.shape != array.shape:
        raise ValueError(
            f"Reconstruction shape {reconstructed.shape} "
            f"does not match original shape {array.shape}"
        )

    if not np.isfinite(
        reconstructed
    ).all():
        raise ValueError(
            "Reconstruction contains non-finite values"
        )

    error = (
        array
        - reconstructed
    )

    mae = float(
        np.mean(
            np.abs(
                error
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                np.square(
                    error
                )
            )
        )
    )

    return {
        "reconstructed": reconstructed.reshape(-1),
        "effective_ratio": float(
            result.effective_ratio
        ),
        "mae": mae,
        "rmse": rmse,
        "normalized_mae": normalized_error(
            mae,
            array,
        ),
        "normalized_rmse": normalized_error(
            rmse,
            array,
        ),
    }


def baseline_metrics_path(
    data,
):
    safe_name = data[
        "file_name"
    ].removesuffix(
        ".npz"
    )

    return (
        RESULT_ROOT
        / "baseline"
        / safe_name
        / "metrics.json"
    )


def load_baseline_metrics(
    data,
):
    path = baseline_metrics_path(
        data
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw baseline for KPI {data['kpi_id']}. "
            f"Run scripts/run_kpi_baseline.py first."
        )

    return load_json(
        path
    )


def condition_root(
    method,
    data,
    ratio,
):
    safe_name = data[
        "file_name"
    ].removesuffix(
        ".npz"
    )

    return (
        RESULT_ROOT
        / "compression"
        / method
        / safe_name
        / f"{method}_{ratio}x"
    )


def result_row(
    method,
    data,
    ratio,
    metrics,
):
    return {
        "kpi_id": data["kpi_id"],
        "file_name": data["file_name"],
        "compression_method": method,
        "target_ratio": ratio,
        **metrics,
    }


def run_condition(
    method,
    compressor,
    data,
    ratio,
    force,
):
    root = condition_root(
        method,
        data,
        ratio,
    )

    metrics_path = (
        root
        / "metrics.json"
    )

    if (
        metrics_path.exists()
        and not force
    ):
        return load_json(
            metrics_path
        )

    train_compression = compress_series(
        data["train_value"],
        compressor,
        ratio,
    )

    test_compression = compress_series(
        data["test_value"],
        compressor,
        ratio,
    )

    metrics = run_experiment(
        train_compression["reconstructed"],
        data["train_label"],
        test_compression["reconstructed"],
        data["test_label"],
        root,
        f"{method}_{ratio}x",
    )

    metrics.update(
        {
            "compression_method": method,
            "target_ratio": ratio,
            "train_effective_ratio": train_compression[
                "effective_ratio"
            ],
            "test_effective_ratio": test_compression[
                "effective_ratio"
            ],
            "train_reconstruction_mae": train_compression[
                "mae"
            ],
            "train_reconstruction_rmse": train_compression[
                "rmse"
            ],
            "train_reconstruction_normalized_mae": train_compression[
                "normalized_mae"
            ],
            "train_reconstruction_normalized_rmse": train_compression[
                "normalized_rmse"
            ],
            "test_reconstruction_mae": test_compression[
                "mae"
            ],
            "test_reconstruction_rmse": test_compression[
                "rmse"
            ],
            "test_reconstruction_normalized_mae": test_compression[
                "normalized_mae"
            ],
            "test_reconstruction_normalized_rmse": test_compression[
                "normalized_rmse"
            ],
        }
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        metrics_path,
        "w",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
        )

    return metrics


def build_all_results(
    methods,
    ratios,
):
    rows = []
    data_sets = load_analysis_eligible_kpis()

    for data in data_sets:
        baseline = load_baseline_metrics(
            data
        )

        rows.append(
            {
                "kpi_id": data["kpi_id"],
                "file_name": data["file_name"],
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
                **baseline,
            }
        )

        for method in methods:
            for ratio in ratios:
                path = (
                    condition_root(
                        method,
                        data,
                        ratio,
                    )
                    / "metrics.json"
                )

                if not path.exists():
                    continue

                metrics = load_json(
                    path
                )

                rows.append(
                    result_row(
                        method,
                        data,
                        ratio,
                        metrics,
                    )
                )

    return pd.DataFrame(
        rows
    )


def add_deltas(
    frame,
):
    if frame.empty:
        return frame

    baselines = (
        frame[
            frame["target_ratio"] == 1
        ][
            [
                "kpi_id",
                "pr_auc",
                "roc_auc",
                "raw_best_f1",
            ]
        ]
        .rename(
            columns={
                "pr_auc": "baseline_pr_auc",
                "roc_auc": "baseline_roc_auc",
                "raw_best_f1": "baseline_raw_best_f1",
            }
        )
    )

    merged = frame.merge(
        baselines,
        on="kpi_id",
        how="left",
    )

    merged["delta_pr_auc"] = (
        merged["pr_auc"]
        - merged["baseline_pr_auc"]
    )

    merged["delta_roc_auc"] = (
        merged["roc_auc"]
        - merged["baseline_roc_auc"]
    )

    merged["delta_raw_best_f1"] = (
        merged["raw_best_f1"]
        - merged["baseline_raw_best_f1"]
    )

    return merged


def aggregate_results(
    frame,
):
    compressed = frame[
        frame["target_ratio"] > 1
    ].copy()

    if compressed.empty:
        return pd.DataFrame()

    grouped = compressed.groupby(
        [
            "compression_method",
            "target_ratio",
        ],
        as_index=False,
    )

    rows = []

    for (
        method,
        ratio,
    ), group in grouped:
        rows.append(
            {
                "compression_method": method,
                "target_ratio": ratio,
                "kpi_count": len(group),
                "mean_effective_ratio": group[
                    "test_effective_ratio"
                ].mean(),
                "mean_pr_auc": group[
                    "pr_auc"
                ].mean(),
                "std_pr_auc": group[
                    "pr_auc"
                ].std(),
                "median_pr_auc": group[
                    "pr_auc"
                ].median(),
                "mean_delta_pr_auc": group[
                    "delta_pr_auc"
                ].mean(),
                "median_delta_pr_auc": group[
                    "delta_pr_auc"
                ].median(),
                "mean_roc_auc": group[
                    "roc_auc"
                ].mean(),
                "mean_delta_roc_auc": group[
                    "delta_roc_auc"
                ].mean(),
                "mean_raw_best_f1": group[
                    "raw_best_f1"
                ].mean(),
                "mean_delta_raw_best_f1": group[
                    "delta_raw_best_f1"
                ].mean(),
                "mean_test_mae": group[
                    "test_reconstruction_mae"
                ].mean(),
                "mean_test_rmse": group[
                    "test_reconstruction_rmse"
                ].mean(),
                "mean_test_normalized_mae": group[
                    "test_reconstruction_normalized_mae"
                ].mean(),
                "mean_test_normalized_rmse": group[
                    "test_reconstruction_normalized_rmse"
                ].mean(),
            }
        )

    return pd.DataFrame(
        rows
    ).sort_values(
        [
            "compression_method",
            "target_ratio",
        ]
    )


def write_summaries(
    methods,
    ratios,
):
    output_root = (
        RESULT_ROOT
        / "summary"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = build_all_results(
        methods,
        ratios,
    )

    all_results = add_deltas(
        all_results
    )

    all_results.to_csv(
        output_root
        / "all_kpi_results.csv",
        index=False,
    )

    aggregate = aggregate_results(
        all_results
    )

    aggregate.to_csv(
        output_root
        / "aggregate_by_method_ratio.csv",
        index=False,
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(
            COMPRESSORS.keys()
        ),
        default=list(
            COMPRESSORS.keys()
        ),
    )

    parser.add_argument(
        "--ratios",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.ratios is None:
        ratios = COMPRESSED_RATIOS
    else:
        ratios = tuple(
            args.ratios
        )

    if any(
        ratio < 2
        or ratio > 100
        for ratio in ratios
    ):
        raise ValueError(
            "Compressed ratios must be between 2 and 100."
        )

    data_sets = load_analysis_eligible_kpis()

    for data in data_sets:
        load_baseline_metrics(
            data
        )

    total = (
        len(data_sets)
        * len(args.methods)
        * len(ratios)
    )

    completed = 0

    for data in data_sets:
        for method in args.methods:
            compressor = COMPRESSORS[
                method
            ]()

            for ratio in ratios:
                completed += 1

                print()
                print(
                    f"[{completed}/{total}] "
                    f"KPI {data['kpi_id']} "
                    f"{method.upper()} {ratio}x"
                )

                try:
                    metrics = run_condition(
                        method,
                        compressor,
                        data,
                        ratio,
                        args.force,
                    )

                    print(
                        f"PR-AUC={metrics['pr_auc']:.6f} "
                        f"ROC-AUC={metrics['roc_auc']:.6f} "
                        f"F1={metrics['raw_best_f1']:.6f}"
                    )

                except Exception as exc:
                    print(
                        f"FAILED: {exc}"
                    )

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                write_summaries(
                    args.methods,
                    ratios,
                )

    write_summaries(
        args.methods,
        ratios,
    )


if __name__ == "__main__":
    main()
