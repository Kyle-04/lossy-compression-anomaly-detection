import numpy as np

from .base import Compressor, CompressionResult


class PAACompressor(Compressor):
    def compress_reconstruct(self, data, ratio):
        data = np.asarray(data, dtype=np.float64)

        if data.ndim == 1:
            data = data[:, None]

        n_rows, n_features = data.shape
        block_size = int(ratio)

        blocks = []
        reconstructed_blocks = []

        for start in range(0, n_rows, block_size):
            end = min(start + block_size, n_rows)

            block = data[start:end]
            mean = block.mean(axis=0)

            blocks.append(mean)

            reconstructed_blocks.append(
                np.repeat(
                    mean[None, :],
                    end - start,
                    axis=0,
                )
            )

        compressed = np.vstack(blocks)
        reconstructed = np.vstack(reconstructed_blocks)

        return CompressionResult(
            compressed=compressed,
            reconstructed=reconstructed,
            original_values=data.size,
            stored_values=compressed.size,
        )
