"""
    Heatmap head - the trained part of the model. For every 2 mm cell it answers: is the lesion centre here?

    1. Input: the fused features and the distance to the start point (fusion.py), plus the detector map.
    2. Two 3x3x3 convs -> one score per cell = the heatmap.
    3. Training target: a Gaussian around the true centre, cut to the follow-up lesion mask, so the peak learns to sit
       inside the lesion. Without the mask cut (plain Gaussian): hit 85.2 -> 81.9 %.
    4. Prediction: the highest peak, refined by the weighted mean of the 3^3 cells around it.

    Idea from https://arxiv.org/html/2611.01400v1
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configuration import CELL_MM, OUT_SIZE, REFINE_CELLS
from .fusion import distance_channel, fuse_levels, fusion_layers
from .grid import cell_centres_grid, cell_grid, to_cells, to_voxels


class HeatmapHead(nn.Module):
    """
        Inputs: the fused features, the distance to the start point and (if lesion_map) the detector map.
        Two 3x3x3 convolutions turn them into one score per 2 mm cell.
    """

    def __init__(self, width=32, dropout=0.1, lesion_map=False):
        super().__init__()
        self.uses_lesion_map = lesion_map
        self.reduce = fusion_layers(width)
        self.refine = nn.Sequential(
            nn.Conv3d(width + 1 + int(lesion_map), width, 3, padding=1), nn.InstanceNorm3d(width, affine=True),
            nn.LeakyReLU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(width, width, 3, padding=1), nn.InstanceNorm3d(width, affine=True), nn.LeakyReLU(),
            nn.Conv3d(width, 1, 1),
        )
        self.register_buffer("heatmap_grid", cell_centres_grid())

    def forward(self, fu_feats, sims, start_voxel, lesion_map=None):
        fused = fuse_levels(self.reduce, fu_feats, sims)
        channels = [fused, distance_channel(self.heatmap_grid, start_voxel, like=fused)]
        if self.uses_lesion_map:
            if lesion_map is None:
                raise ValueError("This model needs a lesion map (config 'lesion_map')")
            channels.append(F.avg_pool3d(lesion_map[:, None].to(device=fused.device, dtype=fused.dtype), 2))
        return self.refine(torch.cat(channels, dim=1))[:, 0]


# Loss
def lesion_cells(fu_mask):
    """For every 2 mm heatmap cell: the share of its voxels inside the lesion mask."""
    return F.avg_pool3d(fu_mask[:, None].float(), 2).flatten(1)


def target_distribution(target, sigma_mm, fu_mask=None, mask_weight=0.0):
    """
        The heatmap the model should learn: a Gaussian around the true lesion centre, summing to 1.
        mask_weight=1 cuts the Gaussian to the lesion mask, so the peak learns to sit inside the lesion;
        0 keeps the plain Gaussian. A lesion too small to cover any cell keeps the plain Gaussian.
    """
    t = to_cells(target)[:, None, None, None, :]
    sigma = sigma_mm / CELL_MM
    gauss = torch.exp(-((cell_grid(target.device)[None] - t) ** 2).sum(-1) / (2 * sigma ** 2)).flatten(1)

    if fu_mask is not None and mask_weight > 0:
        inside = lesion_cells(fu_mask.to(gauss.device))
        weighted = gauss * ((1 - mask_weight) + mask_weight * inside)
        covered = weighted.sum(1, keepdim=True) > 1e-6
        gauss = torch.where(covered, weighted, gauss)

    return gauss / gauss.sum(1, keepdim=True)


def heatmap_loss(logits, target, sigma_mm, fu_mask=None, mask_weight=0.0):
    """Cross-entropy between the predicted heatmap and the target heatmap, one value per lesion."""
    target = target.to(logits.device)
    p = target_distribution(target, sigma_mm, fu_mask, mask_weight)
    return -(p * F.log_softmax(logits.flatten(1), 1)).sum(1)


# Prediction
def predict_points(logits, refine_cells=REFINE_CELLS):
    """
        The predicted lesion centre (voxels) of every heatmap: the highest cell, refined by the weighted mean
        of the cells around it (refine_cells on each side).
    """
    prob = F.softmax(logits.detach().flatten(1), 1).view_as(logits)
    grid = cell_grid(logits.device)
    points = []
    for heat in prob:
        peak = np.unravel_index(int(heat.argmax()), heat.shape)
        lo = [max(x - refine_cells, 0) for x in peak]
        hi = [min(x + refine_cells + 1, OUT_SIZE) for x in peak]
        p = heat[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        g = grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        points.append(to_voxels((p[..., None] * g).sum((0, 1, 2)) / p.sum()).cpu().numpy())
    return np.stack(points)