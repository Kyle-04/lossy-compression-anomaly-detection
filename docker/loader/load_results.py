import os
import time
from pathlib import Path

import mysql.connector
import pandas as pd


DB_HOST = os.getenv("DB_HOST", "mysql")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_NAME = os.getenv("DB_NAME", "kpi_research")
DB_USER = os.getenv("DB_USER", "research_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "researchpass")
RESULTS_CSV = Path(
    os.getenv(
        "RESULTS_CSV",
        "/project/results/tables/all_kpi_results_rebuilt.csv",
    )
)

COLUMNS = [
    "kpi_id",
    "file_name",
    "compression_method",
    "target_ratio",
    "condition",
    "train_effective_ratio",
    "test_effective_ratio",
    "pr_auc",
    "roc_auc",
    "raw_best_f1",
    "raw_precision",
    "raw_recall",
    "point_adjusted_f1",
    "test_reconstruction_mae",
    "test_reconstruction_rmse",
    "test_reconstruction_normalized_mae",
    "test_reconstruction_normalized_rmse",
    "delta_pr_auc",
    "delta_roc_auc",
    "delta_raw_best_f1",
    "best_epoch",
    "best_val_loss",
    "runtime_seconds",
    "degenerate_scores",
]


def clean_value(value):
    if pd.isna(value):
        return None

    if isinstance(value, bool):
        return int(value)

    return value.item() if hasattr(value, "item") else value


def connect():
    last_error = None

    for _ in range(30):
        try:
            return mysql.connector.connect(
                host=DB_HOST,
                port=DB_PORT,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
            )
        except mysql.connector.Error as exc:
            last_error = exc
            time.sleep(2)

    raise RuntimeError(f"Could not connect to MySQL: {last_error}")


def main():
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"Results CSV not found: {RESULTS_CSV}\n"
            "Run scripts/build_results.py first so the rebuilt master CSV exists."
        )

    frame = pd.read_csv(RESULTS_CSV)

    missing = [column for column in COLUMNS if column not in frame.columns]

    if missing:
        raise ValueError(
            "Results CSV is missing required columns: " + ", ".join(missing)
        )

    connection = connect()
    cursor = connection.cursor()

    sql = '''
        INSERT INTO experiment_results (
            kpi_id,
            file_name,
            compression_method,
            target_ratio,
            condition_name,
            train_effective_ratio,
            test_effective_ratio,
            pr_auc,
            roc_auc,
            raw_best_f1,
            raw_precision,
            raw_recall,
            point_adjusted_f1,
            test_reconstruction_mae,
            test_reconstruction_rmse,
            test_reconstruction_normalized_mae,
            test_reconstruction_normalized_rmse,
            delta_pr_auc,
            delta_roc_auc,
            delta_raw_best_f1,
            best_epoch,
            best_val_loss,
            runtime_seconds,
            degenerate_scores
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON DUPLICATE KEY UPDATE
            file_name = VALUES(file_name),
            condition_name = VALUES(condition_name),
            train_effective_ratio = VALUES(train_effective_ratio),
            test_effective_ratio = VALUES(test_effective_ratio),
            pr_auc = VALUES(pr_auc),
            roc_auc = VALUES(roc_auc),
            raw_best_f1 = VALUES(raw_best_f1),
            raw_precision = VALUES(raw_precision),
            raw_recall = VALUES(raw_recall),
            point_adjusted_f1 = VALUES(point_adjusted_f1),
            test_reconstruction_mae = VALUES(test_reconstruction_mae),
            test_reconstruction_rmse = VALUES(test_reconstruction_rmse),
            test_reconstruction_normalized_mae =
                VALUES(test_reconstruction_normalized_mae),
            test_reconstruction_normalized_rmse =
                VALUES(test_reconstruction_normalized_rmse),
            delta_pr_auc = VALUES(delta_pr_auc),
            delta_roc_auc = VALUES(delta_roc_auc),
            delta_raw_best_f1 = VALUES(delta_raw_best_f1),
            best_epoch = VALUES(best_epoch),
            best_val_loss = VALUES(best_val_loss),
            runtime_seconds = VALUES(runtime_seconds),
            degenerate_scores = VALUES(degenerate_scores)
    '''

    records = []

    for _, row in frame.iterrows():
        values = [clean_value(row[column]) for column in COLUMNS]
        values[-1] = int(bool(values[-1])) if values[-1] is not None else 0
        records.append(tuple(values))

    cursor.executemany(sql, records)
    connection.commit()

    cursor.execute("SELECT COUNT(*) FROM experiment_results")
    count = cursor.fetchone()[0]

    print(
        f"Imported/updated {len(records)} rows. "
        f"Database now contains {count} experiment rows."
    )

    cursor.close()
    connection.close()


if __name__ == "__main__":
    main()
