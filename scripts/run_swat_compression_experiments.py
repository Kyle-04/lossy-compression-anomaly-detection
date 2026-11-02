from pathlib import Path
import gc
import json
import sys

import pandas as pd
import torch


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from scripts.run_lstm_baseline import run_experiment
from src.compression.metrics import reconstruction_metrics
from src.compression.paa import PAACompressor


DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "SWaT"
    / "processed"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "paa"
)

RATIOS = (
    range(
        2,
        101,
        4,
    )
)


def main():
    train_df = pd.read_csv(
        DATA_ROOT
        / "train.csv"
    )

    test_df = pd.read_csv(
        DATA_ROOT
        / "test.csv"
    )

    labels = test_df[
        "label"
    ].copy()

    train_features = train_df.to_numpy(
        dtype=float
    )

    test_features = (
        test_df
        .drop(
            columns=[
                "label"
            ]
        )
        .to_numpy(
            dtype=float
        )
    )

    feature_names = list(
        train_df.columns
    )

    compressor = PAACompressor()
    summary_rows = []

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    for ratio in RATIOS:
        condition_name = (
            f"paa_{ratio}x"
        )

        print()
        print(
            "=" * 70
        )
        print(
            f"Running {condition_name}"
        )
        print(
            "=" * 70
        )

        train_compression = (
            compressor.compress_reconstruct(
                train_features,
                ratio,
            )
        )

        test_compression = (
            compressor.compress_reconstruct(
                test_features,
                ratio,
            )
        )

        train_fidelity = (
            reconstruction_metrics(
                train_features,
                train_compression.reconstructed,
            )
        )

        test_fidelity = (
            reconstruction_metrics(
                test_features,
                test_compression.reconstructed,
            )
        )

        reconstructed_train_df = (
            pd.DataFrame(
                train_compression.reconstructed,
                columns=feature_names,
            )
        )

        reconstructed_test_df = (
            pd.DataFrame(
                test_compression.reconstructed,
                columns=feature_names,
            )
        )

        reconstructed_test_df[
            "label"
        ] = labels.to_numpy()

        condition_root = (
            RESULT_ROOT
            / f"{ratio}x"
        )

        metrics = run_experiment(
            train_df=reconstructed_train_df,
            test_df=reconstructed_test_df,
            result_root=condition_root,
            condition_name=condition_name,
        )

        metrics.update(
            {
                "compression_method": "PAA",
                "target_ratio": ratio,
                "train_effective_ratio": float(
                    train_compression.effective_ratio
                ),
                "test_effective_ratio": float(
                    test_compression.effective_ratio
                ),
                "train_reconstruction_mae": train_fidelity[
                    "mae"
                ],
                "train_reconstruction_rmse": train_fidelity[
                    "rmse"
                ],
                "test_reconstruction_mae": test_fidelity[
                    "mae"
                ],
                "test_reconstruction_rmse": test_fidelity[
                    "rmse"
                ],
            }
        )

        with open(
            condition_root
            / "metrics.json",
            "w",
        ) as file:
            json.dump(
                metrics,
                file,
                indent=2,
            )

        summary_rows.append(
            metrics
        )

        del train_compression
        del test_compression
        del reconstructed_train_df
        del reconstructed_test_df

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        RESULT_ROOT
        / "summary.csv",
        index=False,
    )

    print()
    print(
        "PAA experiments complete."
    )

    print(
        summary[
            [
                "condition",
                "target_ratio",
                "test_effective_ratio",
                "test_reconstruction_mae",
                "test_reconstruction_rmse",
                "pr_auc",
                "roc_auc",
                "raw_best_f1",
                "raw_precision",
                "raw_recall",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
