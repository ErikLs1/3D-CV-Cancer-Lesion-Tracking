"""
    Template matching show us how much every follow-up position looks like baseline lesion, using the encoder features.
    The similarity maps are inputs for the heatmap head. Basically a way of finding and locating the smaller sub-image inside a larger image.
"""
# https://pubmed.ncbi.nlm.nih.gov/35442886/

import numpy as np
import torch
import torch.nn.functional as F
 
from ..configuration import CENTRE, INPUT_SIZE, LEVELS, OUT_SIZE, PATCH
 
def template_maps(bl_feats, fu_feats):
    """
        Per level: how similar every follow-up position is to the baseline lesion WITH its surroundings
        (cosine similarity of a PATCH^3 feature patch around the lesion, averaged over the patch).
    """
    maps = []
    for level, bl, fu in zip(LEVELS, bl_feats, fu_feats):
        B, C, n = bl.shape[:3]
        half, c = PATCH[level] // 2, n // 2
        template = F.normalize(bl[:, :, c - half:c + half + 1, c - half:c + half + 1, c - half:c + half + 1], dim=1)
 
        # groups=B: every lesion is compared only with its own template
        fu_n = F.normalize(fu, dim=1).reshape(1, B * C, n, n, n)
        similarity = F.conv3d(fu_n, template, padding=half, groups=B)
        maps.append(similarity.reshape(B, 1, n, n, n) / PATCH[level] ** 3)
    return maps
 
def template_shift(n):
    """
        The template is centred on feature cell n//2, which sits (n//2 + 0.5) * stride - 0.5 voxels from the crop corner.
        That is not exactly the lesion centre (47.5), so this half-cell offset (in voxels) has to be removed again.
    """
    stride = INPUT_SIZE // n
    return (n // 2 + 0.5) * stride - 0.5 - CENTRE
 
def template_points(sim, level):
    """Best-matching follow-up point (input voxels) from one level's template map."""
    n = sim.shape[-1]
    s = F.interpolate(sim, size=(INPUT_SIZE,) * 3, mode="trilinear", align_corners=False)[:, 0]
    best = s.flatten(1).argmax(1).cpu().numpy()
    return np.stack(np.unravel_index(best, (INPUT_SIZE,) * 3), 1) - template_shift(n)
 
def to_output_grid(sim, shift):
    """
        Resample a similarity map onto the 48^3 heatmap grid (2 mm cells), so that every cell holds the similarity
        for 'the lesion centre is in THIS cell'. `shift` removes the template's half-cell offset.
    """
    n = sim.shape[-1]
    cell_centres = torch.arange(OUT_SIZE, device=sim.device) * (INPUT_SIZE / OUT_SIZE) + 0.5   # in 1 mm voxels
    index = (cell_centres + 0.5 + shift) / (INPUT_SIZE / n) - 0.5                            # in feature cells
    coord = 2 * (index + 0.5) / n - 1                                                        # grid_sample units
    grid = torch.stack(torch.meshgrid(coord, coord, coord, indexing="ij"), -1).flip(-1)
    grid = grid[None].expand(len(sim), -1, -1, -1, -1)
    return F.grid_sample(sim, grid, mode="bilinear", padding_mode="border", align_corners=False)
 
 
# Old matching (lesion only, no surroundings). The model does not use it, only the diagnostics do.
def lesion_fingerprint(bl_feats, bl_mask):
    """Average baseline feature vector inside the lesion, one per level. bl_mask: (B, 96, 96, 96)."""
    mask = bl_mask[:, None].to(bl_feats[0].device)
    fingerprints = []
    for f in bl_feats:
        m = F.adaptive_max_pool3d(mask, f.shape[2:])
        empty = m.flatten(1).sum(1) == 0
        if empty.any():                                  # tiny lesion: use the centre voxel
            c = [s // 2 for s in f.shape[2:]]
            m[empty, :, c[0], c[1], c[2]] = 1
        fingerprints.append((f * m).sum((2, 3, 4)) / m.sum((2, 3, 4)))
    return fingerprints
 
def similarity_maps(fu_feats, fingerprints):
    """Cosine similarity of every follow-up voxel to the baseline fingerprint, per level."""
    maps = []
    for f, fp in zip(fu_feats, fingerprints):
        maps.append((F.normalize(f, dim=1) * F.normalize(fp, dim=1)[:, :, None, None, None]).sum(1, keepdim=True))
    return maps
