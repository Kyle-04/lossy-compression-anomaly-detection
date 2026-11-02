from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

SWAT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "SWaT"
)

OUTPUT_ROOT = (
    SWAT_ROOT
    / "processed"
)


def clean_columns(
    dataframe,
):
    dataframe = (
        dataframe.copy()
    )

    dataframe.columns = [
        str(column).strip()
        for column
        in dataframe.columns
    ]

    return dataframe


def find_label_column(
    dataframe,
):
    for column in dataframe.columns:
        normalized = (
            column
            .strip()
            .lower()
        )

        if normalized in {
            "normal/attack",
            "normal_attack",
            "attack",
            "label",
        }:
            return column

    raise ValueError(
        "Could not find SWaT label column."
    )


def find_timestamp_column(
    dataframe,
):
    for column in dataframe.columns:
        normalized = (
            column
            .strip()
            .lower()
        )

        if normalized in {
            "timestamp",
            "time",
            "date",
        }:
            return column

    return None


def convert_label(
    value,
):
    value = (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
    )

    if value == "normal":
        return 0

    if value in {
        "attack",
        "anomaly",
        "abnormal",
        "1",
    }:
        return 1

    try:
        return int(
            float(value)
        )
    except ValueError:
        raise ValueError(
            f"Unknown label value: {value}"
        )


def main():
    normal_path = (
        SWAT_ROOT
        / "SWaT_Dataset_Normal_v1.xlsx"
    )

    attack_path = (
        SWAT_ROOT
        / "SWaT_Dataset_Attack_v0.xlsx"
    )

    normal = pd.read_excel(
        normal_path,
        header=1,
    )

    attack = pd.read_excel(
        attack_path,
        header=1,
    )

    normal = clean_columns(
        normal
    )

    attack = clean_columns(
        attack
    )

    attack_label_column = (
        find_label_column(
            attack
        )
    )

    normal_label_column = None

    try:
        normal_label_column = (
            find_label_column(
                normal
            )
        )
    except ValueError:
        pass

    timestamp_column = (
        find_timestamp_column(
            attack
        )
    )

    if timestamp_column is not None:
        attack = attack.drop(
            columns=[
                timestamp_column
            ]
        )

        if (
            timestamp_column
            in normal.columns
        ):
            normal = normal.drop(
                columns=[
                    timestamp_column
                ]
            )

    if (
        normal_label_column
        is not None
    ):
        normal = normal.drop(
            columns=[
                normal_label_column
            ]
        )

    attack_labels = (
        attack[
            attack_label_column
        ]
        .map(
            convert_label
        )
        .astype(int)
    )

    attack = attack.drop(
        columns=[
            attack_label_column
        ]
    )

    normal = normal.apply(
        pd.to_numeric,
        errors="coerce",
    )

    attack = attack.apply(
        pd.to_numeric,
        errors="coerce",
    )

    normal = normal.replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    )

    attack = attack.replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    )

    normal = normal.ffill().bfill()

    attack = attack.ffill().bfill()

    common_columns = [
        column
        for column
        in normal.columns
        if column
        in attack.columns
    ]

    normal = normal[
        common_columns
    ]

    attack = attack[
        common_columns
    ]

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    normal.to_csv(
        OUTPUT_ROOT
        / "train.csv",
        index=False,
    )

    test = attack.copy()

    test[
        "label"
    ] = attack_labels.to_numpy()

    test.to_csv(
        OUTPUT_ROOT
        / "test.csv",
        index=False,
    )

    print(
        f"Train shape: "
        f"{normal.shape}"
    )

    print(
        f"Test shape: "
        f"{attack.shape}"
    )

    print(
        f"Feature count: "
        f"{len(common_columns)}"
    )

    print(
        f"Anomaly points: "
        f"{attack_labels.sum()}"
    )

    print(
        f"Anomaly percentage: "
        f"{100 * attack_labels.mean():.4f}%"
    )


if __name__ == "__main__":
    main()
