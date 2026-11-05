"""
    Sanity checks run before training. Every check prints 'ok' or stops the notebook with 'CHECK FAILED'.
"""

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from ..configuration import CENTRE, FU_STORED, INPUT_SIZE, LEVELS, OUT_SIZE, VOXEL_MM, CropKey
from ..helpers import get_ct_scan_path, get_NIfTI_file_header
from ..model.fusion import distance_channel
from ..model.heatmap import heatmap_loss, predict_points, target_distribution, to_cells
from ..model.matching import template_maps, template_points, template_shift, to_output_grid
from .train import CropDataset, inside, run_model

def check(condition, message):
    assert condition, "CHECK FAILED: " + message
    print("  ok  -", message)

# Data
def check_split(train_set, val_set):
    print("Data and split")
    check(len(train_set) > 0 and len(val_set) > 0, "train and val are not empty")
    check(not set(train_set.pid) & set(val_set.pid), "no patient is in both train and val")

def check_crops(sample):
    """The cached crops of some lesions agree with the CSV points."""
    print(f"Cached crops ({len(sample)} random lesions)")
    errors_centre, errors_reg, bl_offsets = [], [], []
    for row in sample.itertuples():
        crop = np.load(row.file)
        right_shape = crop[CropKey.BL_CT].shape == (INPUT_SIZE,) * 3 and crop[CropKey.FU_CT].shape == (FU_STORED,) * 3
        assert right_shape, f"wrong crop shape in {row.file} - delete the cache folder if crop settings changed"
        assert np.isfinite(crop[CropKey.FU_CT].astype(np.float32)).all(), f"NaN/inf in {row.file}"

        # follow-up lesion centre from the mask vs. our target
        labels = crop[CropKey.FU_LAB]
        if np.any(labels == row.lesion_id):
            centre = np.argwhere(labels == row.lesion_id).mean(axis=0)
            errors_centre.append(np.linalg.norm(centre - crop[CropKey.TARGET]) * VOXEL_MM)

        # start point error straight from the CSV vs. from the crop
        spacing = get_NIfTI_file_header(get_ct_scan_path(row.pid, "FU", row.img_fu))[1]
        direct = np.linalg.norm((row.fu - row.start) * spacing)
        from_crop = np.linalg.norm(crop[CropKey.TARGET] - (FU_STORED - 1) / 2) * VOXEL_MM
        errors_reg.append(abs(direct - from_crop))

        bl_mask = crop[CropKey.BL_MASK]
        bl_offsets.append(np.linalg.norm(np.argwhere(bl_mask > 0).mean(axis=0) - CENTRE) if bl_mask.any() else 0.0)

    check(np.median(errors_centre) < 1.0, f"target sits on the FU lesion (median {np.median(errors_centre):.2f} mm)")
    check(max(errors_reg) < 0.01, "registration error from crops == registration error from CSV")
    check(np.median(bl_offsets) < 1.0, f"baseline lesion is centred in its crop (median {np.median(bl_offsets):.2f} mm)")

def check_orientation(sample):
    print("Scan orientation (baseline vs follow-up of the same lesions)")
    same = []
    for r in sample.itertuples():
        bl_affine = get_NIfTI_file_header(get_ct_scan_path(r.pid, "BL", r.img_bl))[2]
        fu_affine = get_NIfTI_file_header(get_ct_scan_path(r.pid, "FU", r.img_fu))[2]
        same.append(nib.aff2axcodes(bl_affine) == nib.aff2axcodes(fu_affine))
    check(all(same), "baseline and follow-up scans have the same axis orientation")

def check_training_windows(train_ok, config, fingerprint, draws=200):
    print(f"Training windows ({draws} random draws)")
    ds = CropDataset(train_ok, True, config, fingerprint)
    check(all(inside(ds[int(i)][CropKey.TARGET].numpy()) for i in np.random.randint(0, len(ds), draws)),
          "the target is inside every training window")

def check_start_point_position(train_ok, val_set, config, fingerprint, draws=20):
    """The start point moves together with the training window, so the true offset stays the same."""
    print("Registration coordinate checks")
    val_item = CropDataset(val_set, False, config, fingerprint)[0]
    check(torch.allclose(val_item[CropKey.REG_VOXEL], torch.full((3,), CENTRE)),
          "validation registration is at crop center")

    train_ds = CropDataset(train_ok, True, config, fingerprint)
    expected = train_ok.iloc[0].target - (FU_STORED - 1) / 2
    for i in range(draws):
        item = train_ds[0]
        offset = item[CropKey.TARGET].numpy() - item[CropKey.REG_VOXEL].numpy()
        check(np.allclose(offset, expected, atol=1e-4), f"training shift {i + 1}: relative displacement preserved")

def check_data(train_set, val_set, train_ok, config, fingerprint):
    """All data checks: split, cached crops, scan orientation, training windows, start point position."""
    check_split(train_set, val_set)
    sample = pd.concat([train_set, val_set]).sample(min(20, len(train_set) + len(val_set)), random_state=1)
    check_crops(sample)
    check_orientation(sample)
    check_training_windows(train_ok, config, fingerprint)
    check_start_point_position(train_ok, val_set, config, fingerprint)

# Model
def check_model(encoder, model, batch, config):
    """Output shape, loss, gradients, coordinate bookkeeping and the distance channel."""
    print("Model")
    logits = run_model(encoder, model, batch)
    check(logits.shape == (len(batch[CropKey.TARGET]),) + (OUT_SIZE,) * 3, "model outputs one 48^3 heatmap per lesion")
    loss = heatmap_loss(logits, batch[CropKey.TARGET], config["sigma_mm"]).mean()
    check(bool(torch.isfinite(loss)), f"loss is finite ({loss.item():.2f})")
    loss.backward()
    check(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None) > 0,
          "gradients reach the heatmap head")
    check(all(p.grad is None for p in encoder.parameters()), "encoder stays frozen (no gradients)")
    model.zero_grad()

    # 1 mm voxels <-> 2 mm cells: a heatmap that IS the target must give back the target
    fake_targets = torch.rand(100, 3) * (INPUT_SIZE - 11) + 5
    perfect = torch.log(target_distribution(fake_targets, config["sigma_mm"]) + 1e-12).view(-1, *(OUT_SIZE,) * 3)
    err = np.linalg.norm(predict_points(perfect) - fake_targets.numpy(), axis=1) * VOXEL_MM
    check(np.median(err) < 0.5 and err.max() < 1.0,
          f"a perfect heatmap gives back the true centre (median {np.median(err):.2f} mm, max {err.max():.2f} mm)")

    # the point plain template matching picks must hold (almost) the highest similarity on the heatmap grid too.
    # Compared by similarity VALUE, not by position: a lesion with two equally good matches (common in liver)
    # can pick either one, which is not a misalignment.
    with torch.no_grad():
        sim = template_maps(encoder(batch[CropKey.BL_CT]), encoder(batch[CropKey.FU_CT]))[LEVELS.index(2)]
        on_grid = to_output_grid(sim, template_shift(sim.shape[-1]))[:, 0]
    cells = np.clip(np.rint(to_cells(template_points(sim, 2))).astype(int), 0, OUT_SIZE - 1)
    at_template = on_grid[torch.arange(len(cells)), cells[:, 0], cells[:, 1], cells[:, 2]]
    value_gap = float((on_grid.flatten(1).max(1).values - at_template).max())
    check(value_gap < 0.01, f"similarity map is aligned with the heatmap grid (similarity gap {value_gap:.4f})")

    print("Dynamic registration-distance checks")
    grid = model.heatmap_grid.detach().cpu()
    reg = torch.tensor([[47.5, 47.5, 47.5], [35.5, 47.5, 47.5]])
    distance = distance_channel(grid, reg, like=grid)[:, 0]
    check(distance.shape == (2, OUT_SIZE, OUT_SIZE, OUT_SIZE), "distance map has correct shape")
    for i in range(2):
        nearest_cell = np.array(np.unravel_index(distance[i].argmin().item(), distance[i].shape))
        nearest_position = nearest_cell * (INPUT_SIZE / OUT_SIZE) + 0.5
        check(np.linalg.norm(nearest_position - reg[i].numpy()) <= np.sqrt(3) * (INPUT_SIZE / OUT_SIZE) / 2 + 1e-5,
              f"sample {i}: distance minimum follows registration")