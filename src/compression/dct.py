import numpy as np
from scipy.fft import dct, idct

from .base import Compressor, CompressionResult


class DCTCompressor(Compressor):
    def compress_reconstruct(self, data, ratio):
        data = np.asarray(
            data,
            dtype=np.float64,
        )

        if data.ndim == 1:
            data = data[:, None]

        if ratio <= 1:
            reconstructed = data.copy()

            return CompressionResult(
                compressed=data.copy(),
                reconstructed=reconstructed,
                original_values=data.size,
                stored_values=data.size,
            )

        n_rows, n_features = data.shape

        coefficients = dct(
            data,
            axis=0,
            norm="ortho",
        )

        retained_count = max(
            1,
            int(
                np.ceil(
                    n_rows
                    / ratio
                )
            ),
        )

        retained = coefficients[
            :retained_count
        ].copy()

        compressed_coefficients = np.zeros_like(
            coefficients
        )

        compressed_coefficients[
            :retained_count
        ] = retained

        reconstructed = idct(
            compressed_coefficients,
            axis=0,
            norm="ortho",
        )

        return CompressionResult(
            compressed=retained,
            reconstructed=reconstructed,
            original_values=data.size,
            stored_values=retained.size,
        )
