"""
    Train the heatmap head
"""

import time
 
import numpy as np
import pandas as pd
import torch
 
from ..configuration import CENTRE, INPUT_SIZE, STORED_MARGIN, VOXEL_MM, CropKey
from ..model.heatmap import heatmap_loss, predict_points
from ..helpers import cpm
from ..model.matching import template_maps
from ..preprocessing.normalisation import normalise
from .detector import load_map


# Training windows
def window_range(target, max_shift_mm):
    """Per axis: smallest and largest window start that keeps the target >= 2 voxels inside the 96^3 window."""
    max_shift = int(max_shift_mm / VOXEL_MM)
    lo = np.maximum(np.ceil(target - (INPUT_SIZE - 3)), STORED_MARGIN - max_shift).astype(int)
    hi = np.minimum(np.floor(target - 2), STORED_MARGIN + max_shift).astype(int)
    return lo, hi
 
def has_valid_window(target, max_shift_mm):
    """True if at least one training window contains the target."""
    lo, hi = window_range(target, max_shift_mm)
    return bool(np.all(lo <= hi))
 
def inside(target):
    """True if a point (voxels of the 96^3 window) is inside the window."""
    return bool(np.all((target >= 0) & (target <= INPUT_SIZE - 1)))
 
 
class CropDataset(torch.utils.data.Dataset):
    """
        One item per lesion: baseline crop (96^3) and a 96^3 window of the stored follow-up crop (128^3).
        Training: the window is shifted at random (simulated start point error), but always contains the target.
        Validation: the window is always centred on the start point.
    """
 
    def __init__(self, table, train, config, fingerprint=None):
        self.table = table.reset_index(drop=True)
        self.train = train
        self.config = config            # uses "normalization" and "max_shift_mm"
        self.fingerprint = fingerprint  # only needed for the "nnunet_ct" normalisation
 
    def __len__(self):
        return len(self.table)
 
    def __getitem__(self, i):
        crop = np.load(self.table.file[i])
        target = crop[CropKey.TARGET]
 
        if self.train:
            lo, hi = window_range(target, self.config["max_shift_mm"])
            start = np.array([torch.randint(int(l), int(h) + 1, (1,)).item() for l, h in zip(lo, hi)])
        else:
            start = np.full(3, STORED_MARGIN)
        window = tuple(slice(s, s + INPUT_SIZE) for s in start)
 
        # where the start point is inside the chosen window
        registration_voxel = (STORED_MARGIN + CENTRE - start).astype(np.float32)
 
        method = self.config["normalization"]
        bl_ct = normalise(crop[CropKey.BL_CT], crop[CropKey.BL_STATS], method, self.fingerprint)
        fu_ct = normalise(crop[CropKey.FU_CT][window], crop[CropKey.FU_STATS], method, self.fingerprint)
        fu_lab = crop[CropKey.FU_LAB][window]

        item = {
            CropKey.BL_CT: torch.from_numpy(bl_ct),
            CropKey.BL_MASK: torch.from_numpy(crop[CropKey.BL_MASK].astype(np.float32)),
            CropKey.FU_CT: torch.from_numpy(fu_ct),
            CropKey.FU_LAB: torch.from_numpy(fu_lab.astype(np.int64)),
            CropKey.FU_MASK: torch.from_numpy(fu_lab == self.table.lesion_id[i]),   # only this lesion (for the loss)
            CropKey.TARGET: torch.from_numpy((target - start).astype(np.float32)),     # in input voxels (1 mm)
            CropKey.INDEX: i,
            CropKey.REG_VOXEL: torch.from_numpy(registration_voxel),
        }
        lesion_map = self.config.get("lesion_map")
        if lesion_map is not None and lesion_map.get("maps"):          # the detector's lesion probability (0..1)
            item[CropKey.LESION_MAP] = torch.from_numpy(
                np.ascontiguousarray(load_map(lesion_map["maps"], self.table.file[i])[window]))
        elif lesion_map is not None:                                    # true masks (oracle test)
            item[CropKey.LESION_MAP] = torch.from_numpy(self.lesion_map(fu_lab, i, lesion_map.get("drop", 0.0)))
        return item

    def lesion_map(self, fu_lab, i, drop):
        """
            Experiment: 0/1 map of the follow-up lesions in the window, made from the TRUE labels = a perfect lesion
            detector (how much could a real one help at most?). It marks all lesions, not only the tracked one.
            drop: share of lesions left out at random, like a detector that misses some (the tracked one too).
            Validation leaves out the same lesions every epoch (random numbers seeded by the lesion's row).
        """
        labels = np.unique(fu_lab[fu_lab > 0])
        if drop > 0 and labels.size:
            rng = np.random.default_rng(None if self.train else i)
            labels = labels[rng.random(labels.size) >= drop]
        return np.isin(fu_lab, labels).astype(np.float32)

def make_loader(dataset, config, shuffle=False):
    """DataLoader for a CropDataset. A shuffled (training) loader also drops the last incomplete batch."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
        shuffle=shuffle,
        drop_last=shuffle,
    )
 
# Model
def run_model(encoder, model, batch):
    """Batch -> heatmap logits (B, 48, 48, 48). The lesion map is only in the batch when config 'lesion_map' is set."""
    fu_feats = encoder(batch[CropKey.FU_CT])
    sims = template_maps(encoder(batch[CropKey.BL_CT]), fu_feats)
    return model(fu_feats, sims, batch[CropKey.REG_VOXEL], batch.get(CropKey.LESION_MAP))
 
# Evaluation
@torch.no_grad()
def evaluate(encoder, model, loader, table, sigma_mm, mask_weight=0.0, heatmaps=None):
    """
        Loss and per-lesion errors (mm); the start point is scored on exactly the same lesions.
        The loss only uses lesions whose true centre is inside the window (otherwise there is no target heatmap).
        mask_weight: see target_distribution (0 = plain Gaussian).
        heatmaps: a dict to fill with {lesion: softmax heatmap (48^3, float16)}, for trying other ways to read the
        point out of it later (analysis/near_misses.py). None = not kept.
    """
    model.eval()
    losses, rows = [], []
    for batch in loader:
        logits = run_model(encoder, model, batch)
        targets = batch[CropKey.TARGET].numpy()
 
        ok = torch.tensor([inside(t) for t in targets])
        if ok.any():
            losses += heatmap_loss(logits[ok.to(logits.device)], batch[CropKey.TARGET][ok], sigma_mm,
                                   batch[CropKey.FU_MASK][ok], mask_weight).tolist()
 
        preds = predict_points(logits)
        if heatmaps is not None:
            probs = torch.softmax(logits.float().flatten(1), 1).view_as(logits).cpu().numpy().astype(np.float16)
        for b, i in enumerate(batch[CropKey.INDEX].tolist()):
            lesion_id = int(table.lesion_id[i])
            if heatmaps is not None:
                heatmaps[f"{table.pid[i]}_{lesion_id}"] = probs[b]
            voxel = tuple(np.clip(np.rint(preds[b]).astype(int), 0, INPUT_SIZE - 1))
            label = int(batch[CropKey.FU_LAB][b][voxel])        # which lesion the prediction landed in (0 = none)
            err = (preds[b] - targets[b]) * VOXEL_MM
            rows.append({
                "lesion": f"{table.pid[i]}_{lesion_id}",
                "organ": table.organ[i],
                "model_mm": float(np.linalg.norm(err)),
                "registration_mm": float(np.linalg.norm(CENTRE - targets[b]) * VOXEL_MM),
                "err_x_mm": abs(err[0]),
                "err_y_mm": abs(err[1]),
                "err_z_mm": abs(err[2]),
                "hit": label == lesion_id,
                "wrong_lesion": label not in (0, lesion_id),
                # predicted point in voxels of the 96^3 window (+ STORED_MARGIN = stored 128^3 crop on validation)
                "pred_x": float(preds[b][0]), "pred_y": float(preds[b][1]), "pred_z": float(preds[b][2]),
            })
    model.train()
    loss = float(np.mean(losses)) if losses else float("nan")
    return loss, pd.DataFrame(rows)
 
# Training
def selection_score(row):
    """
        Which epoch is 'best': first the hit rate (prediction inside the lesion mask - how we are judged), then the
        share within 10 mm, then the median error (lower is better) to break ties.
    """
    return (row["val_hit"], row["val_cpm10"], -row["val_median_mm"])
 
def train(encoder, model, train_loader, val_loader, val_set, check_loader, check_set, config, run_dir):
    """
        Train the heatmap head. After every epoch: evaluate on validation and on a training sample without shift
        (check_set), write log.csv and keep the best model as best_model.pt in run_dir. Returns the log as a table.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    log, best, epochs_without_gain = [], None, 0
    mask_weight = config.get("mask_weight", 0.0)        # 0 (or missing) = plain Gaussian target, as before

    for epoch in range(1, config["epochs"] + 1):
        start, losses = time.time(), []
        for batch in train_loader:
            loss = heatmap_loss(run_model(encoder, model, batch), batch[CropKey.TARGET], config["sigma_mm"],
                                batch[CropKey.FU_MASK], mask_weight).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
 
        check_loss, check_res = evaluate(encoder, model, check_loader, check_set, config["sigma_mm"], mask_weight)
        val_loss, val_res = evaluate(encoder, model, val_loader, val_set, config["sigma_mm"], mask_weight)
        row = {
            "epoch": epoch,
            "train_loss": np.mean(losses),
            "train_check_loss": check_loss,
            "val_loss": val_loss,
            "train_median_mm": check_res.model_mm.median(),
            "val_median_mm": val_res.model_mm.median(),
            "val_cpm10": cpm(val_res.model_mm, 10),
            "val_hit": 100 * val_res.hit.mean(),
            "reg_median_mm": val_res.registration_mm.median(),
            "reg_cpm10": cpm(val_res.registration_mm, 10),
        }
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
 
        improved = best is None or selection_score(row) > best
        if improved:
            best, epochs_without_gain = selection_score(row), 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        else:
            epochs_without_gain += 1
 
        print(f"epoch {epoch:2d} | loss train {row['train_loss']:.2f} val {val_loss:.2f} | "
              f"val median {row['val_median_mm']:.1f} mm (reg {row['reg_median_mm']:.1f}) | "
              f"CPM@10 {row['val_cpm10']:.0f}% (reg {row['reg_cpm10']:.0f}%) | hit {row['val_hit']:.0f}% | "
              f"{time.time() - start:.0f}s" + ("  * best" if improved else ""), flush=True)
 
        if epochs_without_gain >= config["patience"]:
            print(f"early stopping: no improvement for {config['patience']} epochs")
            break
 
    return pd.DataFrame(log)