import numpy as np


def reconstruction_metrics(original, reconstructed):
    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)

    error = original - reconstructed

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(np.square(error)))

    return {
        "mae": float(mae),
        "rmse": float(rmse),
    }
