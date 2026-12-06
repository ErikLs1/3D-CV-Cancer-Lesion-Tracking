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
    """One 1x1 convolution per encoder level: the level's features plus its similarity map to `width` channels."""
    return nn.ModuleList([nn.Conv3d(channels + 1, width, 1) for channels in LEVEL_CHANNELS])


def fuse_levels(layers, fu_feats, sims):
    """
        For every level, put the follow-up features and the similarity map on the 48^3 grid and apply its 1x1
        convolution. The levels are then added together.
    """
    fused = 0
    for layer, f, s in zip(layers, fu_feats, sims):
        f = F.interpolate(f, size=(OUT_SIZE,) * 3, mode="trilinear", align_corners=False)
        s = to_output_grid(s, template_shift(s.shape[-1]))
        fused = fused + layer(torch.cat([f, s], 1))
    return fused


def distance_channel(grid, start_voxel, like):
    """
        Distance from every heatmap cell to the start point, scaled by half the crop width.
        It lets the head prefer positions near the start point when the match is unclear.
        Without it: median error +0.8 mm, CPM@10 -4.4 points.
    """
    start = start_voxel.to(device=like.device, dtype=like.dtype)
    grid = grid.to(dtype=like.dtype)
    distance = torch.linalg.vector_norm(grid[None] - start[:, None, None, None, :], dim=-1)
    return (distance / (INPUT_SIZE / 2))[:, None]
