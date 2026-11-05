"""
    Diagnostics: is the model really predicting, how good is matching without any training,
    and can the head memorise a few training lesions?
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..configuration import CENTRE, INPUT_SIZE, LEVELS, STORED_MARGIN, VOXEL_MM, CropKey
from ..helpers import cpm
from ..model.heatmap import HeatmapHead, heatmap_loss, predict_points
from ..model.matching import lesion_fingerprint, similarity_maps, template_maps, template_shift
from ..training.train import CropDataset, make_loader, run_model

def start_point_errors(table):
    """Error (mm) of the start point, i.e. the centre of the stored crop, for every lesion of the table."""
    return np.linalg.norm(np.stack(table.target.values) - STORED_MARGIN - CENTRE, axis=1) * VOXEL_MM

# Diagnostic 1 - is the model really predicting, or hedging at the start point?
@torch.no_grad()
def offsets_vs_truth(encoder, model, loader):
    """Predicted and true offset (mm from the window centre) for every lesion in the loader."""
    model.eval()
    pred, true = [], []
    for batch in loader:
        pred.append((predict_points(run_model(encoder, model, batch)) - CENTRE) * VOXEL_MM)
        true.append((batch[CropKey.TARGET].numpy() - CENTRE) * VOXEL_MM)
    model.train()
    return np.concatenate(pred), np.concatenate(true)

def offset_table(encoder, model, loaders):
    """loaders: {name: loader}. Mean predicted move vs. mean true offset and their correlation per axis."""
    rows = {}
    for name, loader in loaders.items():
        pred, true = offsets_vs_truth(encoder, model, loader)
        corr = [np.corrcoef(pred[:, a], true[:, a])[0, 1] for a in range(3)]
        rows[name] = {"mean predicted move mm": np.linalg.norm(pred, axis=1).mean(),
                      "mean true offset mm": np.linalg.norm(true, axis=1).mean(),
                      "corr x": corr[0], "corr y": corr[1], "corr z": corr[2]}
    return pd.DataFrame(rows).T.round(2)

# Diagnostic 2 - no training at all: the point where the follow-up looks MOST like the baseline lesion
@torch.no_grad()
def similarity_argmax_errors(encoder, loader):
    """{level: errors (mm)} of the lesion-fingerprint similarity argmax."""
    errors = {level: [] for level in LEVELS}
    for batch in loader:
        fu_feats = encoder(batch[CropKey.FU_CT])
        sims = similarity_maps(fu_feats, lesion_fingerprint(encoder(batch[CropKey.BL_CT]), batch[CropKey.BL_MASK]))
        targets = batch[CropKey.TARGET].numpy()
        for level, s in zip(LEVELS, sims):
            s = F.interpolate(s, size=(INPUT_SIZE,) * 3, mode="trilinear", align_corners=False)[:, 0]
            best = s.flatten(1).argmax(1).cpu().numpy()
            points = np.stack(np.unravel_index(best, (INPUT_SIZE,) * 3), 1)
            errors[level] += list(np.linalg.norm(points - targets, axis=1) * VOXEL_MM)
    return errors

def similarity_argmax_table(encoder, loader, table):
    """Start point vs. similarity argmax per level (median and CPM@10)."""
    reg = start_point_errors(table)
    rows = {"registration": {"median mm": np.median(reg), "CPM@10": cpm(reg, 10)}}
    for level, e in similarity_argmax_errors(encoder, loader).items():
        rows[f"similarity argmax L{level}"] = {"median mm": np.median(e), "CPM@10": cpm(e, 10)}
    return pd.DataFrame(rows).T.round(1)

# Diagnostic 2b - lesion fingerprint vs. lesion + surroundings (template), with / without a search radius
@torch.no_grad()
def matching_errors(encoder, loader, radius_mm=24):
    """{(level, method, search): errors (mm)}."""
    axis = torch.arange(INPUT_SIZE, device=encoder.device, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    far = (grid - CENTRE).norm(dim=-1) * VOXEL_MM > radius_mm          # outside the search radius
    errors = {}
    for batch in loader:
        bl_feats, fu_feats = encoder(batch[CropKey.BL_CT]), encoder(batch[CropKey.FU_CT])
        targets = batch[CropKey.TARGET].numpy()
        fingerprint_sims = similarity_maps(fu_feats, lesion_fingerprint(bl_feats, batch[CropKey.BL_MASK]))
        for level, fp_sim, tm_sim in zip(LEVELS, fingerprint_sims, template_maps(bl_feats, fu_feats)):
            for method, sim, shift in [("fingerprint", fp_sim, 0.0), ("template", tm_sim, template_shift(tm_sim.shape[-1]))]:
                s = F.interpolate(sim, size=(INPUT_SIZE,) * 3, mode="trilinear", align_corners=False)[:, 0]
                for search, mask in [("whole window", None), (f"within {radius_mm} mm", far)]:
                    if mask is not None:
                        s = s.masked_fill(mask, -1e9)
                    best = s.flatten(1).argmax(1).cpu().numpy()
                    points = np.stack(np.unravel_index(best, (INPUT_SIZE,) * 3), 1) - shift
                    key = (f"L{level}", method, search)
                    errors.setdefault(key, []).extend(np.linalg.norm(points - targets, axis=1) * VOXEL_MM)
    return errors

def matching_tables(encoder, lesions, config, fingerprint, normalizations=("nnunet_ct", "scan_zscore")):
    """{normalisation: table of median mm and CPM@10 per level, method and search}. Crops are in HU: no re-caching."""
    tables = {}
    for normalization in normalizations:
        loader = make_loader(CropDataset(lesions, False, {**config, "normalization": normalization}, fingerprint), config)
        rows = {key: {"median mm": np.median(e), "CPM@10": cpm(np.array(e), 10)}
                for key, e in matching_errors(encoder, loader).items()}
        table = pd.DataFrame(rows).T.round(1)
        tables[normalization] = table.unstack([1, 2]).swaplevel(0, 2, axis=1).sort_index(axis=1)
    return tables

# Diagnostic 3 - overfit test: can the head memorise 8 training lesions? (no dropout, no shift)
def overfit_test(encoder, table, config, fingerprint, n=8, steps=301):
    tiny = table.head(n).reset_index(drop=True)
    with torch.no_grad():                                      # encoder is frozen -> compute its features once
        cached = []
        for batch in torch.utils.data.DataLoader(CropDataset(tiny, False, config, fingerprint), batch_size=4):
            fu_feats = encoder(batch[CropKey.FU_CT])
            cached.append((fu_feats, template_maps(encoder(batch[CropKey.BL_CT]), fu_feats),
                           batch[CropKey.REG_VOXEL], batch[CropKey.TARGET]))

    probe = HeatmapHead(dropout=0.0).to(encoder.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    registration = np.median(np.concatenate([np.linalg.norm(t.numpy() - CENTRE, axis=1) for _, _, _, t in cached]))
    for step in range(steps):
        for fu_feats, sims, reg, target in cached:
            loss = heatmap_loss(probe(fu_feats, sims, reg), target, config["sigma_mm"]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if step % 50 == 0:
            probe.eval()
            with torch.no_grad():
                err = np.concatenate([np.linalg.norm(predict_points(probe(f, s, r)) - t.numpy(), axis=1)
                                      for f, s, r, t in cached])
            probe.train()
            print(f"step {step:3d} | loss {loss.item():6.2f} | median error {np.median(err):5.1f} mm "
                  f"(registration {registration:.1f} mm)")