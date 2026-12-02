"""
    The heatmap grid: 48^3 cells of 2 mm over the 96^3 window of 1 mm voxels. Cell i holds voxels 2i and 2i + 1, so its
    centre is at voxel 2i + 0.5.
"""

import torch

from ..configuration import INPUT_SIZE, OUT_SIZE


def to_cells(points):
    """1 mm voxel coordinates -> heatmap cell coordinates."""
    return (points - 0.5) / (INPUT_SIZE / OUT_SIZE)


def to_voxels(cells):
    """Heatmap cell coordinates -> 1 mm voxel coordinates."""
    return cells * (INPUT_SIZE / OUT_SIZE) + 0.5


def cell_grid(device=None):
    """(48, 48, 48, 3): the cell coordinates of every heatmap cell."""
    axis = torch.arange(OUT_SIZE, dtype=torch.float32, device=device)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)


def cell_centres(device=None):
    """(48,): centre of every cell along one axis, in 1 mm voxels (0.5, 2.5, ..., 94.5)."""
    return to_voxels(torch.arange(OUT_SIZE, dtype=torch.float32, device=device))


def cell_centres_grid():
    """(48, 48, 48, 3): position of every heatmap cell centre in 1 mm voxels of the 96^3 window."""
    return to_voxels(cell_grid())
