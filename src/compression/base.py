from dataclasses import dataclass

import numpy as np


@dataclass
class CompressionResult:
    compressed: object
    reconstructed: np.ndarray
    original_values: int
    stored_values: int

    @property
    def effective_ratio(self):
        return self.original_values / self.stored_values


class Compressor:
    def compress_reconstruct(self, data, ratio):
        raise NotImplementedError
