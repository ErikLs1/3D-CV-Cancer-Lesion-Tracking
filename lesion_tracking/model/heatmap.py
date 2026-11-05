"""
    The trained part of the model, a small head that turns the follow-up features and 
    the template similarity maps intor a heatmap of where the lesion center is.
    Basically asks - For every single pixel in this feature map, how likely is it that the target feature or point is here?
"""
# https://arxiv.org/html/2611.01400v1

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
 
from ..configuration import CELL_MM, INPUT_SIZE, OUT_SIZE, REFINE_CELLS
from .fusion import cell_centres_grid, distance_channel, fuse_levels, fusion_layers


def to_cells(points):
    """1 mm voxel coordinates -> heatmap cell coordinates."""
    return (points - 0.5) / (INPUT_SIZE / OUT_SIZE)
 
def to_voxels(cells):
    """Heatmap cell coordinates -> 1 mm voxel coordinates."""
    return cells * (INPUT_SIZE / OUT_SIZE) + 0.5
 
def cell_grid(device):
    """(48, 48, 48, 3): the cell coordinates of every heatmap cell."""
    axis = torch.arange(OUT_SIZE, dtype=torch.float32, device=device)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)

class HeatmapHead(nn.Module):
    """
        Per level: [follow-up features + template similarity map] -> 1x1 conv -> 48^3 grid (2 mm cells) -> summed.
        One extra input channel: distance from the start point, so the model can learn to prefer nearby positions
        when the match is ambiguous (e.g. liver). Two 3x3x3 convs -> one score per cell = heatmap logits.
    """

    def __init__(self, width=32, dropout=0.1):
        super().__init__()
        self.reduce = fusion_layers(width)
        self.refine = nn.Sequential(
            nn.Conv3d(width + 1, width, 3, padding=1), nn.InstanceNorm3d(width, affine=True), nn.LeakyReLU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(width, width, 3, padding=1), nn.InstanceNorm3d(width, affine=True), nn.LeakyReLU(),
            nn.Conv3d(width, 1, 1),
        )
        self.register_buffer("heatmap_grid", cell_centres_grid())

    def forward(self, fu_feats, sims, registration_voxel):
        fused = fuse_levels(self.reduce, fu_feats, sims)
        distance = distance_channel(self.heatmap_grid, registration_voxel, like=fused)
        return self.refine(torch.cat([fused, distance], dim=1))[:, 0]     # (B, 48, 48, 48) logits

# Loss
def target_distribution(target, sigma_mm):
    """Gaussian around the true centre on the heatmap grid, summing to 1. target: (B, 3) in 1 mm voxels."""
    t = to_cells(target)[:, None, None, None, :]
    sigma = sigma_mm / CELL_MM
    gauss = torch.exp(-((cell_grid(target.device)[None] - t) ** 2).sum(-1) / (2 * sigma ** 2)).flatten(1)
    return gauss / gauss.sum(1, keepdim=True)
 
def heatmap_loss(logits, target, sigma_mm):
    """Cross-entropy between softmax(heatmap) and the Gaussian around the true centre -> one value per lesion."""
    target = target.to(logits.device)
    return -(target_distribution(target, sigma_mm) * F.log_softmax(logits.flatten(1), 1)).sum(1)

# Prediction
def predict_points(logits):
    """
        Heatmap peak, refined by the weighted mean of its 7x7x7 neighbourhood -> (B, 3) in 1 mm voxels.
        (Refining below the 2 mm cell size; the full-map mean would be pulled towards other bright spots.)
    """
    prob = F.softmax(logits.detach().flatten(1), 1).view_as(logits)
    grid = cell_grid(logits.device)
    points = []
    for heat in prob:
        peak = np.unravel_index(int(heat.argmax()), heat.shape)
        lo = [max(x - REFINE_CELLS, 0) for x in peak]
        hi = [min(x + REFINE_CELLS + 1, OUT_SIZE) for x in peak]
        p = heat[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        g = grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        points.append(to_voxels((p[..., None] * g).sum((0, 1, 2)) / p.sum()).cpu().numpy())
    return np.stack(points)