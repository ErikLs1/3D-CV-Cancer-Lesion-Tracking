"""
    Fusion: combines several sets of features into one feature map, so the head sees all clues together.

    Per encoder level, the follow-up features and the template similarity map are put on the 48^3 heatmap grid and
    summed over the levels; the distance to the start point is added as one more channel.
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
        Distance from every heatmap cell to the start point, divided by half of the crop width -> (B, 1, 48, 48, 48).
        Lets the model prefer nearby positions when the match is ambiguous (e.g. liver).
        Needed: a head retrained with zeros here had a 0.8 mm larger median error and CPM@10 -4.4 on val
        (docs/analysis/model_analysis.md).
    """
    start = start_voxel.to(device=like.device, dtype=like.dtype)
    grid = grid.to(dtype=like.dtype)
    distance = torch.linalg.vector_norm(grid[None] - start[:, None, None, None, :], dim=-1)
    return (distance / (INPUT_SIZE / 2))[:, None]
