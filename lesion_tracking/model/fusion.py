"""
    Basically a way of combining multiple seat of features into a single representation of a vector.
    The goal is to give model a more complete understanding of the image that features can provide on their own.

    The follow-up features and template similarity maps of every encoder level are summed into one feature map and 
    distance to the start point is added as one more channel.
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

def cell_centres_grid():
    """(48, 48, 48, 3): position of every heatmap cell centre in 1 mm voxels of the 96^3 window."""
    cell_centres = torch.arange(OUT_SIZE, dtype=torch.float32) * (INPUT_SIZE / OUT_SIZE) + 0.5
    return torch.stack(torch.meshgrid(cell_centres, cell_centres, cell_centres, indexing="ij"), dim=-1)

def distance_channel(grid, registration_voxel, like):
    """
        Distance from every heatmap cell to the start point, divided by half of the crop width -> (B, 1, 48, 48, 48).
        Lets the model prefer nearby positions when the match is ambiguous (e.g. liver).
        Needed: a head retrained with zeros here had a 0.8 mm larger median error and CPM@10 -4.4 on val
        (docs/analysis/model_analysis.md).
    """
    reg = registration_voxel.to(device=like.device, dtype=like.dtype)
    grid = grid.to(dtype=like.dtype)
    distance = torch.linalg.vector_norm(grid[None] - reg[:, None, None, None, :], dim=-1)
    return (distance / (INPUT_SIZE / 2))[:, None]
