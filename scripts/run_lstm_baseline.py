from pathlib import Path
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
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
from torch.utils.data import (
    DataLoader,
    Dataset,
)
from scipy.stats import norm


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.lstm_ed.model import (
    LSTMEncoderDecoder,
)


DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "SWaT"
    / "processed"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "baseline"
)

SEED = 42
SEQUENCE_LENGTH = 100
STRIDE = 10
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.25
PATIENCE = 15
PCA_EXPLAINED_VARIANCE = 0.90


class WindowDataset(
    Dataset
):
    def __init__(
        self,
        data,
        sequence_length,
        stride,
    ):
        self.data = torch.tensor(
            data,
            dtype=torch.float32,
        )

        self.sequence_length = (
            sequence_length
        )

        self.starts = np.arange(
            0,
            len(data)
            - sequence_length
            + 1,
            stride,
        )

    def __len__(
        self,
    ):
        return len(
            self.starts
        )

    def __getitem__(
        self,
        index,
    ):
        start = self.starts[
            index
        ]

        end = (
            start
            + self.sequence_length
        )

        return self.data[
            start:end
        ]


def set_seed(
    seed,
):
    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    torch.cuda.manual_seed_all(
        seed
    )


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
        scores
        >= threshold
    ).astype(int)

    adjusted_predictions = (
        point_adjust_predictions(
            predictions,
            labels,
        )
    )

    return {
        "pr_auc":
            float(
                average_precision_score(
                    labels,
                    scores,
                )
            ),
        "roc_auc":
            float(
                roc_auc_score(
                    labels,
                    scores,
                )
            ),
        "raw_best_f1":
            float(
                f1_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
        "raw_precision":
            float(
                precision_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
        "raw_recall":
            float(
                recall_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
        "raw_threshold":
            threshold,
        "point_adjusted_f1":
            float(
                f1_score(
                    labels,
                    adjusted_predictions,
                    zero_division=0,
                )
            ),
        "point_adjusted_precision":
            float(
                precision_score(
                    labels,
                    adjusted_predictions,
                    zero_division=0,
                )
            ),
        "point_adjusted_recall":
            float(
                recall_score(
                    labels,
                    adjusted_predictions,
                    zero_division=0,
                )
            ),
    }


def moving_average(
    values,
    window,
):
    cumulative = np.cumsum(
        values,
        dtype=float,
    )

    cumulative[
        window:
    ] = (
        cumulative[
            window:
        ]
        - cumulative[
            :-window
        ]
    )

    return (
        cumulative[
            window - 1:
        ]
        / window
    )


def dynamic_gaussian_scores(
    normal_errors,
    test_errors,
    long_window=100000,
    short_window=1,
):
    channel_scores = []

    for channel in range(
        test_errors.shape[1]
    ):
        normal_channel = (
            normal_errors[
                :,
                channel
            ]
        )

        test_channel = (
            test_errors[
                :,
                channel
            ]
        )

        if short_window == 1:
            short_means = (
                test_channel.copy()
            )
        else:
            short_means = np.concatenate(
                [
                    test_channel[
                        :short_window - 1
                    ],
                    moving_average(
                        test_channel,
                        short_window,
                    ),
                ]
            )

        if (
            len(normal_channel)
            >= long_window - 1
        ):
            history = normal_channel[
                -(long_window - 1):
            ]
        else:
            history = np.pad(
                normal_channel,
                (
                    long_window
                    - 1
                    - len(normal_channel),
                    0,
                ),
                mode="edge",
            )

        full_errors = np.concatenate(
            [
                history,
                test_channel,
            ]
        )

        rolling_mean = (
            pd.Series(
                full_errors
            )
            .rolling(
                window=long_window
            )
            .mean()
            .to_numpy()[
                long_window - 1:
            ]
        )

        rolling_std = (
            pd.Series(
                full_errors
            )
            .rolling(
                window=long_window
            )
            .std()
            .to_numpy()[
                long_window - 1:
            ]
        )

        rolling_std = np.maximum(
            rolling_std,
            1e-6,
        )

        z_scores = (
            short_means
            - rolling_mean
        ) / rolling_std

        tail_probability = norm.sf(
            z_scores
        )

        tail_probability = np.maximum(
            tail_probability,
            1e-300,
        )

        channel_score = -np.log(
            tail_probability
        )

        channel_scores.append(
            channel_score
        )

    channel_scores = np.stack(
        channel_scores,
        axis=1,
    )

    total_scores = np.sum(
        channel_scores,
        axis=1,
    )

    return (
        total_scores,
        channel_scores,
    )


def run_experiment(
    train_df,
    test_df,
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Condition: {condition_name}"
    )

    print(
        f"Device: {device}"
    )

    train_df = train_df.copy()
    test_df = test_df.copy()

    labels = (
        test_df.pop(
            "label"
        )
        .to_numpy(
            dtype=int
        )
    )

    scaler = StandardScaler()

    train = scaler.fit_transform(
        train_df
    )

    test = scaler.transform(
        test_df
    )

    pca = PCA(
        n_components=(
            PCA_EXPLAINED_VARIANCE
        ),
        svd_solver="full",
    )

    pca.fit(
        train
    )

    hidden_size = int(
        pca.n_components_
    )

    print(
        f"Train points: "
        f"{len(train)}"
    )

    print(
        f"Test points: "
        f"{len(test)}"
    )

    print(
        f"Features: "
        f"{train.shape[1]}"
    )

    print(
        f"Hidden size: "
        f"{hidden_size}"
    )

    split = int(
        len(train)
        * (
            1
            - VAL_FRACTION
        )
    )

    train_dataset = (
        WindowDataset(
            train[:split],
            SEQUENCE_LENGTH,
            STRIDE,
        )
    )

    val_dataset = (
        WindowDataset(
            train[split:],
            SEQUENCE_LENGTH,
            STRIDE,
        )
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
            input_size=(
                train.shape[1]
            ),
            hidden_size=(
                hidden_size
            ),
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

    model_path = (
        result_root
        / "best_model.pt"
    )

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0
    no_improvement = 0

    start_time = time.time()

    for epoch in range(
        EPOCHS
    ):
        model.train()

        train_loss = 0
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

        val_loss = 0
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
            f"epoch "
            f"({epoch + 1} / {EPOCHS}) "
            f"train_loss="
            f"{train_loss:.8f} "
            f"val_loss="
            f"{val_loss:.8f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = (
                val_loss
            )

            best_epoch = (
                epoch + 1
            )

            torch.save(
                model.state_dict(),
                model_path,
            )

            no_improvement = 0

        else:
            no_improvement += 1

            if no_improvement >= PATIENCE:
                break

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )
    )

    dataset = WindowDataset(
        test,
        SEQUENCE_LENGTH,
        STRIDE,
    )

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
    )

    reconstruction_sum = np.zeros_like(
        test,
        dtype=np.float64,
    )

    reconstruction_count = np.zeros(
        len(test),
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
                start = dataset.starts[
                    window_index
                ]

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
        test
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

    val_for_scoring = train[
        split:
    ]

    val_score_dataset = WindowDataset(
        val_for_scoring,
        SEQUENCE_LENGTH,
        STRIDE,
    )

    val_score_loader = DataLoader(
        val_score_dataset,
        batch_size=256,
        shuffle=False,
    )

    val_reconstruction_sum = np.zeros_like(
        val_for_scoring,
        dtype=np.float64,
    )

    val_reconstruction_count = np.zeros(
        len(val_for_scoring),
        dtype=np.float64,
    )

    val_window_index = 0

    model.eval()

    with torch.no_grad():
        for batch in val_score_loader:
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
                start = (
                    val_score_dataset.starts[
                        val_window_index
                    ]
                )

                end = (
                    start
                    + SEQUENCE_LENGTH
                )

                val_reconstruction_sum[
                    start:end
                ] += reconstructed[
                    local_index
                ]

                val_reconstruction_count[
                    start:end
                ] += 1

                val_window_index += 1

    val_valid = (
        val_reconstruction_count
        > 0
    )

    val_reconstruction = np.zeros_like(
        val_for_scoring
    )

    val_reconstruction[
        val_valid
    ] = (
        val_reconstruction_sum[
            val_valid
        ]
        / val_reconstruction_count[
            val_valid,
            None,
        ]
    )

    val_errors = np.square(
        val_for_scoring[
            val_valid
        ]
        - val_reconstruction[
            val_valid
        ]
    )

    test_errors = np.square(
        test[
            valid
        ]
        - reconstruction[
            valid
        ]
    )

    scores, channel_scores = (
        dynamic_gaussian_scores(
            normal_errors=val_errors,
            test_errors=test_errors,
            long_window=100000,
            short_window=1,
        )
    )

    metrics = get_metrics(
        scores,
        labels[
            valid
        ],
    )

    inverse_roc_auc = roc_auc_score(
        labels[
            valid
        ],
        -scores,
    )

    print(
        f"Inverse-score ROC-AUC diagnostic: "
        f"{inverse_roc_auc:.6f}"
    )

    runtime = (
        time.time()
        - start_time
    )

    metrics[
        "best_epoch"
    ] = best_epoch

    metrics[
        "best_val_loss"
    ] = float(
        best_val_loss
    )

    metrics[
        "runtime_seconds"
    ] = float(
        runtime
    )

    metrics[
        "condition"
    ] = condition_name

    print()
    print(
        "=========================** Result **============================"
    )

    for key, value in metrics.items():
        if isinstance(
            value,
            float,
        ):
            print(
                f"{key}: "
                f"{value:.6f}"
            )
        else:
            print(
                f"{key}: "
                f"{value}"
            )

    with open(
        result_root
        / "metrics.json",
        "w",
    ) as file:
                json.dump(
            metrics,
            file,
            indent=2,
        )

    return metrics


def main():
    train_df = pd.read_csv(
        DATA_ROOT
        / "train.csv"
    )

    test_df = pd.read_csv(
        DATA_ROOT
        / "test.csv"
    )

    run_experiment(
        train_df=train_df,
        test_df=test_df,
        result_root=RESULT_ROOT,
        condition_name="raw",
    )


if __name__ == "__main__":
    main()
