"""
    Fusion: puts all clues for every position into one feature map for the heatmap head.

    1. Per encoder level: [follow-up features + template similarity map] -> 1x1 conv on the 48^3 heatmap grid.
    2. Sum over the levels.
    3. Add the distance to the start point as one more channel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configuration import INPUT_SIZE, LEVEL_CHANNELS, OUT_SIZE
from .matching import template_shift, to_output_grid


def fusion_layers(width):
    """One 1x1 conv per level: [features + 1 similarity channel] -> `width` channels."""
    return nn.ModuleList([nn.Conv3d(channels + 1, width, 1) for channels in LEVEL_CHANNELS])


def fuse_levels(layers, fu_feats, sims):
    """Per level: [follow-up features + template similarity map] -> 1x1 conv on the 48^3 grid -> summed over levels."""
    fused = 0
    for layer, f, s in zip(layers, fu_feats, sims):
        f = F.interpolate(f, size=(OUT_SIZE,) * 3, mode="trilinear", align_corners=False)
        s = to_output_grid(s, template_shift(s.shape[-1]))
        fused = fused + layer(torch.cat([f, s], 1))
    return fused


def distance_channel(grid, start_voxel, like):
    """
        Distance from every heatmap cell to the start point (divided by half the crop width) -> (B, 1, 48, 48, 48).
        Lets the head prefer nearby positions when the match is unclear. Without it: median +0.8 mm, CPM@10 -4.4.
    """
    start = start_voxel.to(device=like.device, dtype=like.dtype)
    grid = grid.to(dtype=like.dtype)
    distance = torch.linalg.vector_norm(grid[None] - start[:, None, None, None, :], dim=-1)
    return (distance / (INPUT_SIZE / 2))[:, None]
