"""
    Template matching - where in the follow-up does it look like the baseline lesion?

    1. Cut a small feature patch around the baseline lesion: the template (the lesion and its surroundings).
    2. Slide it over the follow-up features and compute the cosine similarity at every position.
    3. The similarity maps (one per encoder level) are inputs of the heatmap head.

    Without it (validation): hit 85.2 -> 84.1 %, within 5 mm 78.0 -> 72.0 %.
    Idea from https://pubmed.ncbi.nlm.nih.gov/35442886/
"""

import torch
import torch.nn.functional as F

from ..configuration import CENTRE, INPUT_SIZE, LEVELS, PATCH
from .grid import cell_centres


def template_maps(bl_feats, fu_feats):
    """
        For every encoder level: how similar each follow-up position is to the baseline template
        (cosine similarity, averaged over the template).
    """
    maps = []
    for level, bl, fu in zip(LEVELS, bl_feats, fu_feats):
        B, C, n = bl.shape[:3]
        half, c = PATCH[level] // 2, n // 2
        template = F.normalize(bl[:, :, c - half:c + half + 1, c - half:c + half + 1, c - half:c + half + 1], dim=1)

        # Every lesion is compared only with its own template
        fu_n = F.normalize(fu, dim=1).reshape(1, B * C, n, n, n)
        similarity = F.conv3d(fu_n, template, padding=half, groups=B)
        maps.append(similarity.reshape(B, 1, n, n, n) / PATCH[level] ** 3)
    return maps


def template_shift(n):
    """
        The template's centre cell is not exactly at the crop centre (voxel 47.5).
        Returns that offset in voxels, so it can be removed again.
    """
    stride = INPUT_SIZE // n
    return (n // 2 + 0.5) * stride - 0.5 - CENTRE


def to_output_grid(sim, shift):
    """
        Resample a similarity map onto the 48^3 heatmap grid, so every cell holds the similarity for
        "the lesion centre is in this cell".
    """
    n = sim.shape[-1]
    index = (cell_centres(sim.device) + 0.5 + shift) / (INPUT_SIZE / n) - 0.5
    coord = 2 * (index + 0.5) / n - 1
    grid = torch.stack(torch.meshgrid(coord, coord, coord, indexing="ij"), -1).flip(-1)
    grid = grid[None].expand(len(sim), -1, -1, -1, -1)
    return F.grid_sample(sim, grid, mode="bilinear", padding_mode="border", align_corners=False)
