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
 
from lesion_tracking.configuration import CELL_MM, INPUT_SIZE, OUT_SIZE, REFINE_CELLS
from lesion_tracking.model.fusion import cell_centres_grid, distance_channel, fuse_levels, fusion_layers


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
        lesion_map=True (experiment): one more channel, a 0/1 map of where follow-up lesions are (share of each 2 mm
        cell inside a lesion). Comes from the true masks for now (upper bound of a lesion detector).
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

    def forward(self, fu_feats, sims, registration_voxel, lesion_map=None):
        fused = fuse_levels(self.reduce, fu_feats, sims)
        channels = [fused, self.distance_scale * distance_channel(self.heatmap_grid, registration_voxel, like=fused)]
        if self.uses_lesion_map:
            if lesion_map is None:
                raise ValueError("This model needs a lesion map (config 'lesion_map')")
            channels.append(F.avg_pool3d(lesion_map[:, None].to(device=fused.device, dtype=fused.dtype), 2))
        return self.refine(torch.cat(channels, dim=1))[:, 0]     # (B, 48, 48, 48) logits

# Loss
def lesion_cells(fu_mask):
    """(B, 96, 96, 96) 0/1 mask of the lesion -> (B, 48^3): the share of every 2 mm heatmap cell inside the lesion."""
    return F.avg_pool3d(fu_mask[:, None].float(), 2).flatten(1)

def target_distribution(target, sigma_mm, fu_mask=None, mask_weight=0.0):
    """
        Gaussian around the true centre on the heatmap grid, summing to 1. target: (B, 3) in 1 mm voxels.

        mask_weight > 0: the Gaussian is multiplied by the follow-up lesion mask, so the target puts (almost) no
        probability on cells outside the lesion. The model then learns "the peak must lie INSIDE the lesion",
        which is what the hit rate measures. A plain Gaussian also rewards points just beside a small lesion.
          0   -> plain Gaussian (old behaviour)
          1   -> Gaussian x mask: zero target outside the lesion
          0.5 -> cells outside the lesion keep half of their Gaussian value
        A lesion too small to cover any cell keeps the plain Gaussian.
    """
    t = to_cells(target)[:, None, None, None, :]
    sigma = sigma_mm / CELL_MM
    gauss = torch.exp(-((cell_grid(target.device)[None] - t) ** 2).sum(-1) / (2 * sigma ** 2)).flatten(1)

    if fu_mask is not None and mask_weight > 0:
        inside = lesion_cells(fu_mask.to(gauss.device))
        weighted = gauss * ((1 - mask_weight) + mask_weight * inside)
        covered = weighted.sum(1, keepdim=True) > 1e-6        # False: lesion does not cover the Gaussian at all
        gauss = torch.where(covered, weighted, gauss)

    return gauss / gauss.sum(1, keepdim=True)

def heatmap_loss(logits, target, sigma_mm, fu_mask=None, mask_weight=0.0):
    """Cross-entropy between softmax(heatmap) and the target distribution -> one value per lesion."""
    target = target.to(logits.device)
    p = target_distribution(target, sigma_mm, fu_mask, mask_weight)
    return -(p * F.log_softmax(logits.flatten(1), 1)).sum(1)

# Prediction
def predict_points(logits, refine_cells=REFINE_CELLS):
    """
        Heatmap peak, refined by the weighted mean of its neighbourhood -> (B, 3) in 1 mm voxels.
        refine_cells: cells on each side of the peak (3 -> 7x7x7 cells, about +-6 mm; 0 -> the peak cell only).
        (Refining below the 2 mm cell size; the full-map mean would be pulled towards other bright spots.)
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