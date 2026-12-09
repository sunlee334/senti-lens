"""Compare rectangular tile indices against original Unicode score-matrix positions."""

import torch

from senti_lens.model import _tile_flat_index


def test_tile_index_vectors_from_lean():
    # These inputs are also evaluated by Model/TileCoordinates.lean.
    for length, block, points in (
        (1, 1, (0,)),
        (385, 256, (0, 255, 256, 384)),
        (769, 384, (0, 383, 384, 767, 768)),
        (70001, 256, (0, 69887, 69888, 70000)),
    ):
        for row in points:
            for col in points:
                row_start = row // block * block
                col_start = col // block * block
                width = min(block, length - col_start)
                local = (row - row_start) * width + col - col_start
                result = _tile_flat_index(torch.tensor(local), width, row_start, col_start, length)
                assert result.item() == row * length + col
