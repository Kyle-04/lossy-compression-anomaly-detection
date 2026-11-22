import numpy as np

from .base import Compressor, CompressionResult


class PLACompressor(Compressor):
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

        block_size = max(
            2,
            int(
                2
                * ratio
            ),
        )

        reconstructed = np.empty_like(
            data
        )

        slopes = []
        intercepts = []

        for start in range(
            0,
            n_rows,
            block_size,
        ):
            end = min(
                start
                + block_size,
                n_rows,
            )

            block = data[
                start:end
            ]

            length = len(
                block
            )

            if length == 1:
                slope = np.zeros(
                    n_features,
                    dtype=np.float64,
                )

                intercept = block[
                    0
                ].copy()

                reconstructed[
                    start:end
                ] = block

            else:
                x = np.arange(
                    length,
                    dtype=np.float64,
                )

                x_mean = x.mean()

                centered_x = (
                    x
                    - x_mean
                )

                denominator = np.sum(
                    centered_x ** 2
                )

                block_mean = block.mean(
                    axis=0
                )

                slope = (
                    centered_x[:, None]
                    * (
                        block
                        - block_mean
                    )
                ).sum(
                    axis=0
                ) / denominator

                intercept = (
                    block_mean
                    - slope
                    * x_mean
                )

                reconstructed[
                    start:end
                ] = (
                    intercept[None, :]
                    + x[:, None]
                    * slope[None, :]
                )

            slopes.append(
                slope
            )

            intercepts.append(
                intercept
            )

        slopes = np.vstack(
            slopes
        )

        intercepts = np.vstack(
            intercepts
        )

        compressed = {
            "slopes": slopes,
            "intercepts": intercepts,
        }

        stored_values = (
            slopes.size
            + intercepts.size
        )

        return CompressionResult(
            compressed=compressed,
            reconstructed=reconstructed,
            original_values=data.size,
            stored_values=stored_values,
        )
