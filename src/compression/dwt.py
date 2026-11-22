import numpy as np
import pywt

from .base import Compressor, CompressionResult


class DWTCompressor(Compressor):
    def __init__(
        self,
        wavelet="db4",
    ):
        self.wavelet = wavelet

    def compress_reconstruct(
        self,
        data,
        ratio,
    ):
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

        reconstructed = np.empty_like(
            data
        )

        compressed = []

        stored_values = 0

        retained_count = max(
            1,
            int(
                np.ceil(
                    n_rows
                    / (
                        2
                        * ratio
                    )
                )
            ),
        )

        for feature_index in range(
            n_features
        ):
            signal = data[
                :,
                feature_index
            ]

            coefficients = pywt.wavedec(
                signal,
                wavelet=self.wavelet,
                mode="periodization",
            )

            coefficient_array, slices = (
                pywt.coeffs_to_array(
                    coefficients
                )
            )

            retained_count_feature = min(
                retained_count,
                coefficient_array.size,
            )

            if (
                retained_count_feature
                >= coefficient_array.size
            ):
                retained_indices = np.arange(
                    coefficient_array.size
                )

            else:
                retained_indices = np.argpartition(
                    np.abs(
                        coefficient_array
                    ),
                    -retained_count_feature,
                )[
                    -retained_count_feature:
                ]

            retained_values = coefficient_array[
                retained_indices
            ].copy()

            sparse_coefficients = np.zeros_like(
                coefficient_array
            )

            sparse_coefficients[
                retained_indices
            ] = retained_values

            reconstructed_coefficients = (
                pywt.array_to_coeffs(
                    sparse_coefficients,
                    slices,
                    output_format="wavedec",
                )
            )

            reconstructed_signal = pywt.waverec(
                reconstructed_coefficients,
                wavelet=self.wavelet,
                mode="periodization",
            )

            reconstructed[
                :,
                feature_index
            ] = reconstructed_signal[
                :n_rows
            ]

            compressed.append(
                {
                    "indices": retained_indices.copy(),
                    "values": retained_values,
                }
            )

            stored_values += (
                retained_indices.size
                + retained_values.size
            )

        return CompressionResult(
            compressed=compressed,
            reconstructed=reconstructed,
            original_values=data.size,
            stored_values=stored_values,
        )
