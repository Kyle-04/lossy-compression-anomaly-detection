from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "KPI"
RAW_ROOT = DATA_ROOT / "raw" / "KPI-Anomaly-Detection" / "Finals_dataset"
PROCESSED_ROOT = DATA_ROOT / "processed"
ENTITY_ROOT = PROCESSED_ROOT / "entities"

TRAIN_ZIP = RAW_ROOT / "phase2_train.csv.zip"
TEST_ZIP = RAW_ROOT / "phase2_ground_truth.hdf.zip"
EXTRACT_ROOT = DATA_ROOT / "raw" / "extracted"

SEQUENCE_LENGTH = 100


def normalize_name(value):
    return str(value).strip().lower().replace("_", " ")


def find_column(frame, candidates):
    normalized = {
        normalize_name(column): column
        for column in frame.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    raise KeyError(
        f"Could not find any of these columns: {candidates}. "
        f"Available columns: {list(frame.columns)}"
    )


def extract_single_file(archive_path, output_root):
    output_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as archive:
        members = [
            member
            for member in archive.namelist()
            if not member.endswith("/")
        ]

        if not members:
            raise ValueError(f"No files found in {archive_path}")

        member = members[0]
        output_path = output_root / Path(member).name

        if not output_path.exists():
            with archive.open(member) as source:
                with open(output_path, "wb") as target:
                    shutil.copyfileobj(source, target)

    return output_path


def anomaly_events(labels):
    values = np.asarray(labels, dtype=int)
    padded = np.pad(values, (1, 1), constant_values=0)
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    lengths = ends - starts
    return starts, ends, lengths


def longest_normal_run(labels):
    normal = (np.asarray(labels, dtype=int) == 0).astype(int)
    padded = np.pad(normal, (1, 1), constant_values=0)
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    if len(starts) == 0:
        return 0

    return int(np.max(ends - starts))


def safe_file_name(kpi_id):
    return (
        str(kpi_id)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def main():
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    ENTITY_ROOT.mkdir(parents=True, exist_ok=True)

    if not TRAIN_ZIP.exists():
        raise FileNotFoundError(TRAIN_ZIP)

    if not TEST_ZIP.exists():
        raise FileNotFoundError(TEST_ZIP)

    train_path = extract_single_file(
        TRAIN_ZIP,
        EXTRACT_ROOT,
    )

    test_path = extract_single_file(
        TEST_ZIP,
        EXTRACT_ROOT,
    )

    train_raw = pd.read_csv(
        train_path,
        low_memory=False,
    )

    test_raw = pd.read_hdf(
        test_path,
    )

    train_id = find_column(
        train_raw,
        ["KPI ID", "kpi_id", "kpi id"],
    )
    train_time = find_column(
        train_raw,
        ["timestamp", "time stamp"],
    )
    train_value = find_column(
        train_raw,
        ["value"],
    )
    train_label = find_column(
        train_raw,
        ["label"],
    )

    test_id = find_column(
        test_raw,
        ["KPI ID", "kpi_id", "kpi id"],
    )
    test_time = find_column(
        test_raw,
        ["timestamp", "time stamp"],
    )
    test_value = find_column(
        test_raw,
        ["value"],
    )
    test_label = find_column(
        test_raw,
        ["label"],
    )

    train = pd.DataFrame(
        {
            "kpi_id": train_raw[train_id].astype(str),
            "timestamp": pd.to_numeric(
                train_raw[train_time],
                errors="coerce",
            ),
            "value": pd.to_numeric(
                train_raw[train_value],
                errors="coerce",
            ),
            "label": pd.to_numeric(
                train_raw[train_label],
                errors="coerce",
            ),
        }
    ).dropna()

    test = pd.DataFrame(
        {
            "kpi_id": test_raw[test_id].astype(str),
            "timestamp": pd.to_numeric(
                test_raw[test_time],
                errors="coerce",
            ),
            "value": pd.to_numeric(
                test_raw[test_value],
                errors="coerce",
            ),
            "label": pd.to_numeric(
                test_raw[test_label],
                errors="coerce",
            ),
        }
    ).dropna()

    train["label"] = train["label"].astype(int)
    test["label"] = test["label"].astype(int)

    train = train[
        train["label"].isin([0, 1])
    ].copy()

    test = test[
        test["label"].isin([0, 1])
    ].copy()

    shared_ids = sorted(
        set(train["kpi_id"])
        & set(test["kpi_id"])
    )

    if not shared_ids:
        raise ValueError("No KPI IDs are shared between train and test")

    rows = []

    for kpi_id in shared_ids:
        train_kpi = (
            train[
                train["kpi_id"] == kpi_id
            ]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        test_kpi = (
            test[
                test["kpi_id"] == kpi_id
            ]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        train_values = train_kpi["value"].to_numpy(
            dtype=np.float32
        )
        train_labels = train_kpi["label"].to_numpy(
            dtype=np.int8
        )
        train_timestamps = train_kpi["timestamp"].to_numpy(
            dtype=np.int64
        )

        test_values = test_kpi["value"].to_numpy(
            dtype=np.float32
        )
        test_labels = test_kpi["label"].to_numpy(
            dtype=np.int8
        )
        test_timestamps = test_kpi["timestamp"].to_numpy(
            dtype=np.int64
        )

        if not np.isfinite(train_values).all():
            raise ValueError(f"{kpi_id}: non-finite train values")

        if not np.isfinite(test_values).all():
            raise ValueError(f"{kpi_id}: non-finite test values")

        _, _, train_event_lengths = anomaly_events(
            train_labels
        )

        _, _, test_event_lengths = anomaly_events(
            test_labels
        )

        file_name = f"{safe_file_name(kpi_id)}.npz"

        np.savez_compressed(
            ENTITY_ROOT / file_name,
            kpi_id=np.asarray(kpi_id),
            train_value=train_values,
            train_label=train_labels,
            train_timestamp=train_timestamps,
            test_value=test_values,
            test_label=test_labels,
            test_timestamp=test_timestamps,
        )

        longest_run = longest_normal_run(
            train_labels
        )

        structurally_eligible = (
            longest_run >= 2 * SEQUENCE_LENGTH
            and len(test_values) >= SEQUENCE_LENGTH
            and int(test_labels.sum()) > 0
            and int((test_labels == 0).sum()) > 0
        )

        rows.append(
            {
                "kpi_id": kpi_id,
                "file_name": file_name,
                "train_points": len(train_values),
                "train_normal_points": int(
                    (train_labels == 0).sum()
                ),
                "train_anomaly_points": int(
                    train_labels.sum()
                ),
                "train_anomaly_events": int(
                    len(train_event_lengths)
                ),
                "longest_normal_train_run": longest_run,
                "test_points": len(test_values),
                "test_anomaly_points": int(
                    test_labels.sum()
                ),
                "test_anomaly_prevalence": float(
                    test_labels.mean()
                ),
                "test_anomaly_events": int(
                    len(test_event_lengths)
                ),
                "test_median_anomaly_duration": (
                    float(np.median(test_event_lengths))
                    if len(test_event_lengths)
                    else np.nan
                ),
                "test_max_anomaly_duration": (
                    int(test_event_lengths.max())
                    if len(test_event_lengths)
                    else 0
                ),
                "structurally_eligible": structurally_eligible,
            }
        )

    manifest = (
        pd.DataFrame(rows)
        .sort_values(
            [
                "structurally_eligible",
                "test_anomaly_events",
                "test_median_anomaly_duration",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    manifest.to_csv(
        PROCESSED_ROOT / "manifest.csv",
        index=False,
    )

    print(
        manifest[
            [
                "kpi_id",
                "train_points",
                "train_normal_points",
                "longest_normal_train_run",
                "test_points",
                "test_anomaly_points",
                "test_anomaly_events",
                "test_median_anomaly_duration",
                "structurally_eligible",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(f"KPI series: {len(manifest)}")
    print(
        f"Structurally eligible: "
        f"{int(manifest['structurally_eligible'].sum())}"
    )
    print(
        f"Total test anomaly events: "
        f"{int(manifest['test_anomaly_events'].sum())}"
    )


if __name__ == "__main__":
    main()
