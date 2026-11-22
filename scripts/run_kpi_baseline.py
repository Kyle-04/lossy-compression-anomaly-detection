from pathlib import Path
import copy
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.lstm_ed.model import LSTMEncoderDecoder


DATA_ROOT = PROJECT_ROOT / "data" / "KPI" / "processed"
RESULT_ROOT = PROJECT_ROOT / "results" / "kpi" / "baseline"

SEED = 42
SEQUENCE_LENGTH = 100
STRIDE = 10
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE = 0.005
VAL_FRACTION = 0.25
PATIENCE = 15
HIDDEN_SIZE = 1


class WindowDataset(Dataset):
    def __init__(
        self,
        data,
        sequence_length,
        stride,
        segment_lengths,
    ):
        self.data = torch.tensor(
            data,
            dtype=torch.float32,
        )

        self.sequence_length = sequence_length
        starts = []
        offset = 0

        for length in segment_lengths:
            length = int(length)

            if length >= sequence_length:
                starts.extend(
                    range(
                        offset,
                        offset + length - sequence_length + 1,
                        stride,
                    )
                )

            offset += length

        if offset != len(data):
            raise ValueError(
                "Segment lengths do not sum to data length"
            )

        self.starts = np.asarray(
            starts,
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(
            self.starts[index]
        )

        return self.data[
            start:start + self.sequence_length
        ]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest():
    path = DATA_ROOT / "manifest.csv"

    if not path.exists():
        raise FileNotFoundError(
            "manifest.csv not found. Run scripts/prepare_kpi.py first."
        )

    return pd.read_csv(
        path
    )


def load_kpi_from_row(row):
    path = (
        DATA_ROOT
        / "entities"
        / row["file_name"]
    )

    with np.load(path) as data:
        return {
            "kpi_id": str(row["kpi_id"]),
            "file_name": str(row["file_name"]),
            "train_value": data["train_value"].astype(np.float64),
            "train_label": data["train_label"].astype(int),
            "test_value": data["test_value"].astype(np.float64),
            "test_label": data["test_label"].astype(int),
        }


def load_all_eligible_kpis():
    manifest = load_manifest()

    eligible = manifest[
        manifest["structurally_eligible"].astype(bool)
    ].copy()

    return [
        load_kpi_from_row(row)
        for _, row in eligible.iterrows()
    ]


def load_analysis_eligible_kpis():
    summary_path = RESULT_ROOT / "baseline_summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            "baseline_summary.csv not found. Run scripts/run_kpi_baseline.py first."
        )

    summary = pd.read_csv(
        summary_path
    )

    if "analysis_eligible" not in summary.columns:
        raise ValueError(
            "baseline_summary.csv does not contain analysis_eligible. "
            "Rerun scripts/run_kpi_baseline.py with the updated script."
        )

    eligible_files = set(
        summary.loc[
            summary["analysis_eligible"].astype(bool),
            "file_name",
        ].astype(str)
    )

    manifest = load_manifest()

    eligible = manifest[
        manifest["file_name"].astype(str).isin(
            eligible_files
        )
    ].copy()

    return [
        load_kpi_from_row(row)
        for _, row in eligible.iterrows()
    ]


def contiguous_normal_segments(
    values,
    labels,
    min_length,
):
    labels = np.asarray(
        labels,
        dtype=int,
    )

    normal = (
        labels == 0
    ).astype(int)

    padded = np.pad(
        normal,
        (1, 1),
        constant_values=0,
    )

    changes = np.diff(
        padded
    )

    starts = np.where(
        changes == 1
    )[0]

    ends = np.where(
        changes == -1
    )[0]

    segments = []

    for start, end in zip(
        starts,
        ends,
    ):
        segment = values[
            start:end
        ]

        if len(segment) >= min_length:
            segments.append(
                segment
            )

    return segments


def split_normal_segments(
    segments,
):
    fit_parts = []
    val_parts = []

    for segment in segments:
        val_size = max(
            int(
                len(segment)
                * VAL_FRACTION
            ),
            SEQUENCE_LENGTH,
        )

        split = (
            len(segment)
            - val_size
        )

        if split < SEQUENCE_LENGTH:
            continue

        fit_parts.append(
            segment[:split]
        )

        val_parts.append(
            segment[split:]
        )

    if not fit_parts:
        raise ValueError(
            "No normal training segment is long enough for train/validation windows"
        )

    return fit_parts, val_parts


def concatenate_segments(
    segments,
):
    return np.concatenate(
        segments,
        axis=0,
    )


def reconstruct_series(
    model,
    data,
    segment_lengths,
    device,
):
    dataset = WindowDataset(
        data,
        SEQUENCE_LENGTH,
        STRIDE,
        segment_lengths,
    )

    if len(dataset) == 0:
        raise ValueError(
            "No reconstruction windows were created"
        )

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
    )

    reconstruction_sum = np.zeros_like(
        data,
        dtype=np.float64,
    )

    reconstruction_count = np.zeros(
        len(data),
        dtype=np.float64,
    )

    window_index = 0
    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(
                device
            )

            reconstructed = (
                model(
                    batch,
                    teacher_forcing=True,
                )
                .cpu()
                .numpy()
            )

            for local_index in range(
                len(reconstructed)
            ):
                start = int(
                    dataset.starts[
                        window_index
                    ]
                )

                end = (
                    start
                    + SEQUENCE_LENGTH
                )

                reconstruction_sum[
                    start:end
                ] += reconstructed[
                    local_index
                ]

                reconstruction_count[
                    start:end
                ] += 1

                window_index += 1

    valid = (
        reconstruction_count
        > 0
    )

    reconstruction = np.zeros_like(
        data
    )

    reconstruction[
        valid
    ] = (
        reconstruction_sum[
            valid
        ]
        / reconstruction_count[
            valid,
            None,
        ]
    )

    return reconstruction, valid


def point_adjust_predictions(
    predictions,
    labels,
):
    predictions = np.asarray(
        predictions
    ).astype(int).copy()

    labels = np.asarray(
        labels
    ).astype(int)

    anomaly_state = False

    for i in range(
        len(labels)
    ):
        if (
            labels[i] == 1
            and predictions[i] == 1
            and not anomaly_state
        ):
            anomaly_state = True

            for j in range(
                i,
                -1,
                -1,
            ):
                if labels[j] == 0:
                    break

                predictions[j] = 1

        elif labels[i] == 0:
            anomaly_state = False

        if anomaly_state:
            predictions[i] = 1

    return predictions


def get_metrics(
    scores,
    labels,
):
    precision_curve, recall_curve, thresholds = (
        precision_recall_curve(
            labels,
            scores,
        )
    )

    f1_curve = (
        2
        * precision_curve[:-1]
        * recall_curve[:-1]
        / (
            precision_curve[:-1]
            + recall_curve[:-1]
            + 1e-12
        )
    )

    best_index = int(
        np.argmax(
            f1_curve
        )
    )

    threshold = float(
        thresholds[
            best_index
        ]
    )

    predictions = (
        scores >= threshold
    ).astype(int)

    adjusted = point_adjust_predictions(
        predictions,
        labels,
    )

    return {
        "pr_auc": float(
            average_precision_score(
                labels,
                scores,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                labels,
                scores,
            )
        ),
        "inverse_score_roc_auc_diagnostic": float(
            roc_auc_score(
                labels,
                -scores,
            )
        ),
        "raw_best_f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "raw_precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "raw_recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "raw_threshold": threshold,
        "point_adjusted_f1": float(
            f1_score(
                labels,
                adjusted,
                zero_division=0,
            )
        ),
        "point_adjusted_precision": float(
            precision_score(
                labels,
                adjusted,
                zero_division=0,
            )
        ),
        "point_adjusted_recall": float(
            recall_score(
                labels,
                adjusted,
                zero_division=0,
            )
        ),
    }


def run_experiment(
    train_value,
    train_label,
    test_value,
    test_label,
    result_root,
    condition_name,
):
    set_seed(
        SEED
    )

    result_root = Path(
        result_root
    )

    result_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_value = np.asarray(
        train_value,
        dtype=np.float64,
    ).reshape(-1, 1)

    test_value = np.asarray(
        test_value,
        dtype=np.float64,
    ).reshape(-1, 1)

    train_label = np.asarray(
        train_label,
        dtype=int,
    )

    test_label = np.asarray(
        test_label,
        dtype=int,
    )

    normal_segments = contiguous_normal_segments(
        train_value,
        train_label,
        2 * SEQUENCE_LENGTH,
    )

    fit_segments, val_segments = split_normal_segments(
        normal_segments
    )

    scaler = StandardScaler()

    scaler.fit(
        concatenate_segments(
            fit_segments
        )
    )

    fit_scaled = [
        scaler.transform(
            segment
        )
        for segment in fit_segments
    ]

    val_scaled = [
        scaler.transform(
            segment
        )
        for segment in val_segments
    ]

    test_scaled = scaler.transform(
        test_value
    )

    train_fit = concatenate_segments(
        fit_scaled
    )

    train_val = concatenate_segments(
        val_scaled
    )

    fit_lengths = [
        len(segment)
        for segment in fit_scaled
    ]

    val_lengths = [
        len(segment)
        for segment in val_scaled
    ]

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_dataset = WindowDataset(
        train_fit,
        SEQUENCE_LENGTH,
        STRIDE,
        fit_lengths,
    )

    val_dataset = WindowDataset(
        train_val,
        SEQUENCE_LENGTH,
        STRIDE,
        val_lengths,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = (
        LSTMEncoderDecoder(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
        )
        .to(
            device
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    criterion = nn.MSELoss()

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0
    best_state = None
    no_improvement = 0
    start_time = time.time()

    for epoch in range(
        EPOCHS
    ):
        model.train()

        train_loss = 0.0
        train_count = 0

        for batch in train_loader:
            batch = batch.to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            reconstruction = model(
                batch,
                teacher_forcing=True,
            )

            loss = criterion(
                reconstruction,
                batch,
            )

            loss.backward()
            optimizer.step()

            train_loss += (
                loss.item()
                * len(batch)
            )

            train_count += len(
                batch
            )

        train_loss /= train_count

        model.eval()
        val_loss = 0.0
        val_count = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(
                    device
                )

                reconstruction = model(
                    batch,
                    teacher_forcing=True,
                )

                loss = criterion(
                    reconstruction,
                    batch,
                )

                val_loss += (
                    loss.item()
                    * len(batch)
                )

                val_count += len(
                    batch
                )

        val_loss /= val_count

        print(
            f"{condition_name} "
            f"epoch ({epoch + 1} / {EPOCHS}) "
            f"train_loss={train_loss:.8f} "
            f"val_loss={val_loss:.8f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            no_improvement = 0

        else:
            no_improvement += 1

            if no_improvement >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(
            "Training completed without producing a best model state"
        )

    model.load_state_dict(
        best_state
    )

    val_reconstruction, val_valid = reconstruct_series(
        model,
        train_val,
        val_lengths,
        device,
    )

    test_reconstruction, test_valid = reconstruct_series(
        model,
        test_scaled,
        [len(test_scaled)],
        device,
    )

    val_errors = np.square(
        train_val[
            val_valid
        ]
        - val_reconstruction[
            val_valid
        ]
    )

    error_mean = float(
        np.mean(
            val_errors
        )
    )

    error_std = max(
        float(
            np.std(
                val_errors
            )
        ),
        1e-8,
    )

    test_errors = np.square(
        test_scaled
        - test_reconstruction
    ).reshape(-1)

    scores = (
        test_errors[
            test_valid
        ]
        - error_mean
    ) / error_std

    scores = np.maximum(
        scores,
        0.0,
    )

    if not np.isfinite(
        scores
    ).all():
        raise ValueError(
            "Anomaly scores contain non-finite values"
        )

    labels = test_label[
        test_valid
    ]

    degenerate_scores = bool(
        np.ptp(scores) <= 0
    )

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "Valid test points do not contain both normal and anomalous labels"
        )

    metrics = get_metrics(
        scores,
        labels,
    )

    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss"] = float(
        best_val_loss
    )
    metrics["runtime_seconds"] = float(
        time.time()
        - start_time
    )
    metrics["condition"] = condition_name
    metrics["valid_test_points"] = int(
        len(labels)
    )
    metrics["valid_test_anomaly_points"] = int(
        labels.sum()
    )
    metrics["degenerate_scores"] = degenerate_scores
    metrics["score_range"] = float(
        np.ptp(scores)
    )

    with open(
        result_root / "metrics.json",
        "w",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
        )

    return metrics


def run_all_baselines(
    force=False,
):
    data_sets = load_all_eligible_kpis()
    rows = []

    for index, data in enumerate(
        data_sets,
        start=1,
    ):
        result_root = (
            RESULT_ROOT
            / data["file_name"].removesuffix(".npz")
        )

        metrics_path = (
            result_root
            / "metrics.json"
        )

        print()
        print(
            f"[{index}/{len(data_sets)}] "
            f"KPI {data['kpi_id']}"
        )

        if (
            metrics_path.exists()
            and not force
        ):
            with open(
                metrics_path,
                "r",
            ) as file:
                metrics = json.load(
                    file
                )

        else:
            try:
                metrics = run_experiment(
                    data["train_value"],
                    data["train_label"],
                    data["test_value"],
                    data["test_label"],
                    result_root,
                    "raw_1x",
                )
            except Exception as exc:
                rows.append(
                    {
                        "kpi_id": data["kpi_id"],
                        "file_name": data["file_name"],
                        "status": "failed",
                        "error": str(exc),
                        "test_anomaly_prevalence": float(
                            np.mean(
                                data["test_label"]
                            )
                        ),
                        "analysis_eligible": False,
                    }
                )

                print(
                    f"FAILED: {exc}"
                )

                continue

        anomaly_prevalence = float(
            np.mean(
                data["test_label"]
            )
        )

        analysis_eligible = (
            metrics["roc_auc"] >= 0.70
            and metrics["pr_auc"] > anomaly_prevalence
        )

        rows.append(
            {
                "kpi_id": data["kpi_id"],
                "file_name": data["file_name"],
                "status": "complete",
                "error": "",
                "test_anomaly_prevalence": anomaly_prevalence,
                "analysis_eligible": analysis_eligible,
                **metrics,
            }
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(
        rows
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        RESULT_ROOT / "baseline_summary.csv",
        index=False,
    )

    completed = summary[
        summary["status"] == "complete"
    ].copy()

    analysis_eligible = summary[
        summary["analysis_eligible"] == True
    ].copy()

    analysis_eligible.to_csv(
        RESULT_ROOT / "eligible_kpis.csv",
        index=False,
    )

    if not completed.empty:
        aggregate = pd.DataFrame(
            {
                "metric": [
                    "pr_auc",
                    "roc_auc",
                    "raw_best_f1",
                    "raw_precision",
                    "raw_recall",
                ],
                "mean": [
                    completed[column].mean()
                    for column in [
                        "pr_auc",
                        "roc_auc",
                        "raw_best_f1",
                        "raw_precision",
                        "raw_recall",
                    ]
                ],
                "std": [
                    completed[column].std()
                    for column in [
                        "pr_auc",
                        "roc_auc",
                        "raw_best_f1",
                        "raw_precision",
                        "raw_recall",
                    ]
                ],
                "median": [
                    completed[column].median()
                    for column in [
                        "pr_auc",
                        "roc_auc",
                        "raw_best_f1",
                        "raw_precision",
                        "raw_recall",
                    ]
                ],
            }
        )

        aggregate.to_csv(
            RESULT_ROOT / "baseline_aggregate.csv",
            index=False,
        )

        print()
        print(
            f"Completed KPI baselines: "
            f"{len(completed)}/{len(data_sets)}"
        )
        print(
            f"Compression-analysis eligible: "
            f"{len(analysis_eligible)}/{len(data_sets)}"
        )
        print(
            f"Macro PR-AUC: "
            f"{completed['pr_auc'].mean():.6f}"
        )
        print(
            f"Macro ROC-AUC: "
            f"{completed['roc_auc'].mean():.6f}"
        )
        print(
            f"Macro Raw F1: "
            f"{completed['raw_best_f1'].mean():.6f}"
        )

    return summary


def main():
    run_all_baselines(
        force=False
    )


if __name__ == "__main__":
    main()
