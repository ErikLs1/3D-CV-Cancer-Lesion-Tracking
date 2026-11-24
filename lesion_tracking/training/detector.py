"""
    Lesion detector (settings: configuration.DETECTORS): a 3D U-Net that marks every lesion in a follow-up crop, from
    the CT only.

    Why: with a map of where the follow-up lesions are, the heatmap head hits 94.5 % (true masks, main-20) instead of
    70.3 % (main-9). This detector is meant to make that map without masks. It is trained on the training patients'
    lesion masks (fu_lab > 0 in the cached crops: all lesions, not only the tracked one); at use time it needs only the
    follow-up CT.

    Data: the cached crops (CropKey), so no new preprocessing. Training: random 96^3 patches of the 128^3 follow-up crop,
    random flips, Dice + BCE loss. A few training patients (tune_share) are held out to pick the best epoch, so the
    validation patients stay untouched for judging the detector. v3 adds small-lesion sampling, a per-lesion recall
    loss and picks the epoch by lesion F1 (train_detector).
    Judging (score_maps): in the 96^3 window the heatmap head sees, per lesion: is the tracked lesion marked, how many
    marked blobs touch no lesion (false alarms), Dice; per organ and lesion size.
"""

import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..configuration import CKPT_PATH, FU_STORED, INPUT_SIZE, STORED_MARGIN, VOXEL_MM, CropKey
from ..model.encoder import build_unet
from ..preprocessing.normalisation import normalise

WINDOW = (slice(STORED_MARGIN, STORED_MARGIN + INPUT_SIZE),) * 3     # the 96^3 window the heatmap head sees


def detector_dir(settings, crop_dir):
    """Folder of one detector: named by its settings and the crop folder it was trained on ("name" and "dir" only
    name the folder, they are not part of the hash, so v1 keeps its old folder v1_<hash>)."""
    key = {k: v for k, v in settings.items() if k not in ("dir", "name")} | {"crops": Path(crop_dir).name}
    digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return Path(settings["dir"]) / f"{settings.get('name', 'v1')}_{digest}"


# Network
def build_detector(pretrained=True, ckpt_path=CKPT_PATH):
    """nnFoundation U-Net with one output channel (lesion logit). pretrained: copy every checkpoint tensor whose name
    and shape match (the encoder and most of the decoder); the rest starts random."""
    unet = build_unet(num_classes=1)
    if pretrained:
        weights = torch.load(ckpt_path, map_location="cpu", weights_only=True)["network_weights"]
        own = unet.state_dict()
        usable = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
        unet.load_state_dict(usable, strict=False)
        print(f"detector: {len(usable)}/{len(own)} tensors from the pretrained U-Net "
              f"({sum(k.startswith('decoder.') for k in usable)} of them decoder)")
    return unet


# Data
def load_followup(file):
    """Normalised follow-up CT (128^3, float32) and the lesion label map (0 = no lesion, else the lesion's number)."""
    crop = np.load(file)
    ct = normalise(crop[CropKey.FU_CT], crop[CropKey.FU_STATS], "scan_zscore")
    return ct, crop[CropKey.FU_LAB].astype(np.int16)


def lesion_index(files, cache):
    """
        Every lesion in every crop (whole 128^3 crop): file, label, centre (crop voxels), diameter (mm, sphere of the
        same volume). Read once from the crops and kept in cache (csv); the crops of a run never change (their folder
        is named by their settings).
    """
    from scipy import ndimage

    cache = Path(cache)
    if cache.exists():
        index = pd.read_csv(cache)
        if set(files) <= set(index.file):
            return index[index.file.isin(set(files))].reset_index(drop=True)
    rows = []
    for f in tqdm(sorted(set(files)), desc="lesion index"):
        labels = np.load(f)[CropKey.FU_LAB]
        for label, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            inside = np.argwhere(labels[box] == label)
            centre = inside.mean(0) + [s.start for s in box]
            rows.append({"file": f, "label": label, "z": centre[0], "y": centre[1], "x": centre[2],
                         "lesion_mm": float((6 * len(inside) / np.pi) ** (1 / 3)) * VOXEL_MM})
    index = pd.DataFrame(rows, columns=["file", "label", "z", "y", "x", "lesion_mm"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{np.random.randint(1 << 30)}.tmp")       # several fold processes may write it at once
    index.to_csv(tmp, index=False)
    tmp.replace(cache)
    return index


class DetectorDataset(torch.utils.data.Dataset):
    """
        Training: random patch + random flips. Evaluation: the whole 128^3 crop. Returns (CT, lesion labels); labels are
        the lesion numbers (0 = background), the loss turns them into 0/1 itself.
        small_centres: per file, centres of its small lesions; with probability small_share the training patch is
        placed so that one of them (chosen at random) lies inside it, at least `margin` voxels from the patch edge.
    """

    def __init__(self, files, train, patch=96, small_centres=None, small_share=0.0, margin=8):
        self.files, self.train, self.patch = list(files), train, patch
        self.small, self.small_share, self.margin = small_centres or {}, small_share, margin

    def __len__(self):
        return len(self.files)

    def corner(self, file):
        centres = self.small.get(file, [])
        if not centres or np.random.rand() >= self.small_share:
            return [np.random.randint(0, FU_STORED - self.patch + 1) for _ in range(3)]
        centre = centres[np.random.randint(len(centres))]
        out = []
        for c in centre:
            low = int(np.clip(np.ceil(c + self.margin - self.patch + 1), 0, FU_STORED - self.patch))
            high = int(np.clip(np.floor(c - self.margin), low, FU_STORED - self.patch))
            out.append(np.random.randint(low, high + 1))
        return out

    def __getitem__(self, i):
        ct, lesions = load_followup(self.files[i])
        if self.train:
            part = tuple(slice(c, c + self.patch) for c in self.corner(self.files[i]))
            ct, lesions = ct[part], lesions[part]
            for axis in range(3):
                if np.random.rand() < 0.5:
                    ct, lesions = np.flip(ct, axis), np.flip(lesions, axis)
        return torch.from_numpy(ct.copy())[None], torch.from_numpy(lesions.copy())[None]


def lesion_recall_loss(prob, labels, min_voxels=8):
    """Mean over the lesions in the batch of (1 - soft recall), soft recall = mean probability over the lesion's
    voxels. Every lesion counts the same however small it is (voxel losses are dominated by big lesions). Pieces of
    lesions cut by the patch edge smaller than min_voxels are left out."""
    losses = []
    for p, lab in zip(prob.flatten(1), labels.flatten(1).long()):
        counts = torch.bincount(lab, minlength=1)
        sums = torch.zeros(len(counts), device=p.device, dtype=p.dtype).scatter_add_(0, lab, p)
        keep = counts >= min_voxels
        keep[0] = False
        if keep.any():
            losses.append(1 - sums[keep] / counts[keep])
    return torch.cat(losses).mean() if losses else prob.sum() * 0


def loss_fn(logits, labels, lesion_weight=0.0):
    """BCE + soft Dice over the batch (lesions are a tiny share of the voxels, Dice keeps them from being ignored),
    + lesion_weight * lesion_recall_loss (v3: small lesions count as much as big ones)."""
    target = (labels > 0).float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    if lesion_weight:
        return bce + dice + lesion_weight * lesion_recall_loss(prob, labels)
    return bce + dice


FLIPS = [dims for n in range(4) for dims in itertools.combinations((2, 3, 4), n)]   # all 8 mirror images


@torch.no_grad()
def predict_probs(model, ct, device, tta=False):
    """(B, 1, n, n, n) normalised CT -> lesion probability, same shape (float32, on the CPU).
    tta: mean over the 8 mirrored inputs (every combination of flipping the 3 axes), 8x slower."""
    model.eval()
    ct = ct.to(device, non_blocking=True)
    total = 0
    for dims in FLIPS if tta else [()]:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(ct.flip(dims) if dims else ct)
        prob = torch.sigmoid(logits.float())
        total = total + (prob.flip(dims) if dims else prob)
    return (total / (len(FLIPS) if tta else 1)).cpu()


@torch.no_grad()
def tune_scores(model, loader, device, small_mm=10):
    """
        Held-out crops, inside the 96^3 window, prediction thresholded at 0.5:
            tune_dice               Dice over all crops (voxels)
            tune_recall             share of the lesions in the window with at least one marked voxel
            tune_recall_small       the same for lesions < small_mm (size of the part inside the window)
            tune_precision          share of marked blobs that touch a lesion
            tune_f1                 2 PR / (P + R) of the two above
    """
    from scipy import ndimage

    inter = total = 0.0
    found, small_found, blobs_on, blobs = [], [], 0, 0
    for ct, labels in loader:
        pred = (predict_probs(model, ct, device) >= 0.5)[(0, 0) + WINDOW].numpy()
        labels = labels[(0, 0) + WINDOW].numpy()
        lesion = labels > 0
        inter += (pred & lesion).sum()
        total += pred.sum() + lesion.sum()
        for label in np.unique(labels[lesion]):
            mask = labels == label
            found.append(bool(pred[mask].any()))
            if (6 * mask.sum() / np.pi) ** (1 / 3) * VOXEL_MM < small_mm:
                small_found.append(found[-1])
        marked, n = ndimage.label(pred)
        blobs += n
        blobs_on += len(set(np.unique(marked[lesion])) - {0})
    recall = float(np.mean(found)) if found else 0.0
    precision = blobs_on / blobs if blobs else 0.0
    return {"tune_dice": 2 * inter / max(total, 1.0), "tune_recall": recall,
            "tune_recall_small": float(np.mean(small_found)) if small_found else np.nan,
            "tune_precision": precision,
            "tune_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


SELECT = {"dice": "tune_dice", "lesion_f1": "tune_f1"}     # settings "select": the held-out score that picks the epoch


# Training
def split_tune(table, share, seed):
    """Hold out a share of the training PATIENTS (all their lesions) to pick the best epoch."""
    patients = np.array(sorted(table.pid.unique()))
    rng = np.random.default_rng(seed)
    tune = set(rng.choice(patients, max(1, int(round(share * len(patients)))), replace=False))
    is_tune = table.pid.isin(tune).values
    return table[~is_tune], table[is_tune]


def train_detector(train_table, settings, out_dir, device, num_workers=8):
    """
        Train the detector on the follow-up crops of train_table (cached crop files in its 'file' column) and keep the
        epoch with the best held-out score (settings "select": Dice, or lesion F1) as out_dir/detector.pt. Skipped if
        that file already exists (delete it to retrain).
        Small lesions (settings "small_mm", v3): crops with a small lesion are drawn small_crop_weight times as often,
        and with probability small_patch_share the patch is placed on one of them; "lesion_loss" adds the per-lesion
        recall loss. detector.pt only appears when training has finished (the best epoch so far is kept in
        detector.pt.part), so a stopped run starts again instead of loading a half-trained detector.
        Returns the trained model (eval mode, on device).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / "detector.pt"
    partial = out_dir / "detector.pt.part"
    model = build_detector(settings["pretrained"] and not weights.exists()).to(device)
    if weights.exists():
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        print(f"detector: loaded {weights} (delete it to train again)")
        return model.eval()

    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    fit, tune = split_tune(train_table, settings["tune_share"], settings["seed"])
    # one crop per follow-up scan region is enough, but every lesion has its own crop: use them all (more positions)
    fit_files, tune_files = fit.file.tolist(), tune.drop_duplicates(["pid", "img_fu"]).file.tolist()
    print(f"detector: training on {len(fit_files)} crops ({fit.pid.nunique()} patients), "
          f"picking the epoch on {len(tune_files)} crops ({tune.pid.nunique()} held-out training patients)")
    (out_dir / "settings.json").write_text(json.dumps(
        {**settings, "tune_patients": sorted(tune.pid.unique())}, indent=2, default=str))

    draws = settings["steps_per_epoch"] * settings["batch_size"]
    small_centres = {}
    if settings.get("small_mm"):
        index = lesion_index(fit_files, Path(settings["dir"]) / f"lesion_index_{Path(fit_files[0]).parent.name}.csv")
        small = index[index.lesion_mm < settings["small_mm"]]
        small_centres = {f: g[["z", "y", "x"]].values.tolist() for f, g in small.groupby("file")}
        crop_weights = [settings.get("small_crop_weight", 1.0) if f in small_centres else 1.0 for f in fit_files]
        sampler = torch.utils.data.WeightedRandomSampler(crop_weights, draws, replacement=True)
        print(f"detector: {len(small_centres)}/{len(fit_files)} crops have a lesion < {settings['small_mm']} mm "
              f"({len(small)} lesions): drawn {settings.get('small_crop_weight', 1.0):g}x as often, patch placed on "
              f"one {100 * settings.get('small_patch_share', 0.0):.0f} % of the time")
    else:
        sampler = torch.utils.data.RandomSampler(range(len(fit_files)), replacement=True, num_samples=draws)
    fit_loader = torch.utils.data.DataLoader(
        DetectorDataset(fit_files, True, settings["patch"], small_centres, settings.get("small_patch_share", 0.0)),
        batch_size=settings["batch_size"], sampler=sampler,
        num_workers=num_workers, pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)
    tune_loader = torch.utils.data.DataLoader(
        DetectorDataset(tune_files, False), batch_size=1, num_workers=num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["epochs"])
    amp = getattr(torch, "amp", None)
    scaler = (amp.GradScaler("cuda", enabled=device.type == "cuda") if hasattr(amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=device.type == "cuda"))
    select = SELECT[settings.get("select", "dice")]
    log, best = [], -1.0
    for epoch in range(1, settings["epochs"] + 1):
        start, losses = time.time(), []
        model.train()
        for ct, lesions in fit_loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(ct.to(device, non_blocking=True))
            loss = loss_fn(logits.float(), lesions.to(device, non_blocking=True), settings.get("lesion_loss", 0.0))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        schedule.step()
        scores = tune_scores(model, tune_loader, device, settings.get("small_mm", 10))
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **scores})
        pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
        improved = scores[select] > best
        if improved:
            best = scores[select]
            torch.save(model.state_dict(), partial)
        print(f"detector epoch {epoch:2d} | loss {np.mean(losses):.3f} | held-out Dice {scores['tune_dice']:.3f}, "
              f"lesions found {scores['tune_recall']:.3f} (< {settings.get('small_mm', 10)} mm "
              f"{scores['tune_recall_small']:.3f}), blobs on a lesion {scores['tune_precision']:.3f}, "
              f"F1 {scores['tune_f1']:.3f} | {time.time() - start:.0f}s" + ("  * best" if improved else ""), flush=True)

    partial.replace(weights)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.eval()


def load_detector(out_dir, device):
    """The finished detector out_dir/detector.pt (eval mode, on device)."""
    weights = Path(out_dir) / "detector.pt"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing: the detector is not trained yet (detector_maps_for_head)")
    model = build_detector(False).to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.eval()


# Maps
def map_file(maps_dir, crop_file):
    return Path(maps_dir) / Path(crop_file).name


def maps_folder(root, tta=False):
    """Where a detector's maps for the head are: root/head_maps, or root/head_maps_tta with flip averaging."""
    return Path(root) / ("head_maps_tta" if tta else "head_maps")


def predict_maps(model, table, maps_dir, device, num_workers=8, tta=False):
    """Lesion probability of every crop in table (128^3, stored as uint8 0..255) -> maps_dir/<crop name>.npz.
    Crops that already have a map are skipped. tta: mean over the 8 mirrored inputs (predict_probs)."""
    maps_dir = Path(maps_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in table.file if not map_file(maps_dir, f).exists()]
    loader = torch.utils.data.DataLoader(DetectorDataset(todo, False), batch_size=1, num_workers=num_workers)
    # loop over the loader itself (not zip(todo, loader)): zip stops before the loader is exhausted, its workers are
    # then never shut down and later forked processes print "AssertionError: can only test a child process"
    for i, (ct, _) in enumerate(tqdm(loader, total=len(todo), desc="detector maps" + (" (8 flips)" if tta else ""))):
        f = todo[i]
        prob = predict_probs(model, ct, device, tta)[0, 0].numpy()
        tmp = map_file(maps_dir, f).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, prob=np.round(prob * 255).astype(np.uint8))
        tmp.replace(map_file(maps_dir, f))
    print(f"detector maps: {len(todo)} new, {len(table) - len(todo)} already there ({maps_dir})")


def load_map(maps_dir, crop_file):
    """Lesion probability 0..1 of a crop (128^3, float32)."""
    return np.load(map_file(maps_dir, crop_file))["prob"].astype(np.float32) / 255


# Maps for training the heatmap head
# The head must learn from maps with the detector's real mistakes. A detector's maps of its OWN training patients are
# too good (it learned those masks), so every training patient gets its map from a detector trained without that
# patient: the training patients are split into folds, one detector per fold (out-of-fold maps). Validation maps come
# from the detector trained on all training patients (det_dir/detector.pt).
def patient_folds(pids, n_folds, seed):
    """n lists of patients (each patient in exactly one)."""
    patients = np.array(sorted(set(pids)))
    order = np.random.default_rng(seed).permutation(len(patients))
    return [set(patients[part]) for part in np.array_split(order, n_folds)]


FULL = "all"        # job name of the detector trained on ALL training patients (root/detector.pt)


def job_dir(root, job):
    return Path(root) if job == FULL else Path(root) / f"fold{job}"


def fold_worker(job, gpu, train_table, settings, root, n_folds, num_workers, tta=False):
    """
        One detector on one GPU. job = fold number: trained on all training patients except the fold's (or loaded, if
        already trained), then maps the fold's crops into maps_folder(root, tta). job = FULL: trained on all training
        patients (root/detector.pt).
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
    else:
        device = torch.device("cpu")
    if job == FULL:
        train_detector(train_table, settings, root, device, num_workers)
        return job
    held_out = patient_folds(train_table.pid, n_folds, settings["seed"])[job]
    model = train_detector(train_table[~train_table.pid.isin(held_out)], settings, job_dir(root, job),
                           device, num_workers)
    predict_maps(model, train_table[train_table.pid.isin(held_out)], maps_folder(root, tta), device, num_workers, tta)
    return job


def detector_maps_for_head(train_table, eval_tables, settings, root, n_folds=5, gpus=None, num_workers=4, tta=False):
    """
        Trains the detectors that are still missing and makes every map the heatmap head needs, all in
        maps_folder(root, tta) (head_maps, or head_maps_tta with flip averaging):
          training lesions - out-of-fold: n_folds detectors, each trained without one fifth of the patients
          eval_tables      - (validation, test, ...) the detector trained on all training patients (root/detector.pt)
        The full detector and the folds run in parallel, one process per GPU (gpus = how many, None = all visible);
        with fewer GPUs than detectors they run in waves, the full detector first. Finished detectors are skipped, so
        running it again continues; a trained fold detector whose maps are missing (e.g. tta=True the first time) only
        makes them. Returns the maps folder.
    """
    root = Path(root)
    maps = maps_folder(root, tta)
    folds = patient_folds(train_table.pid, n_folds, settings["seed"])
    todo = ([FULL] if not (root / "detector.pt").exists() else []) + [
        k for k in range(n_folds)
        if any(not map_file(maps, f).exists() for f in train_table[train_table.pid.isin(folds[k])].file)]
    untrained = [job for job in todo if not (job_dir(root, job) / "detector.pt").exists()]
    if untrained and settings.get("small_mm"):      # once for all training crops, before the folds read it in parallel
        files = train_table.file.tolist()
        lesion_index(files, Path(settings["dir"]) / f"lesion_index_{Path(files[0]).parent.name}.csv")
    gpus = max(1, min(gpus or torch.cuda.device_count() or 1, max(len(todo), 1)))
    waves = -(-len(todo) // gpus)
    print(f"detectors: {n_folds + 1 - len(untrained)} of {n_folds + 1} trained; {len(todo)} job(s) ({len(untrained)} to "
          f"train, {len(todo) - len(untrained)} only making maps{' with 8 flips' if tta else ''}) on {gpus} GPU(s) in "
          f"{waves} wave(s)" + (f" (~{settings['epochs'] * 2.5:.0f} min per wave on a V100)" if untrained else ""))

    if gpus == 1:
        for job in todo:
            fold_worker(job, 0, train_table, settings, root, n_folds, num_workers, tta)
    elif todo:
        run_folds_parallel(todo, gpus, train_table, settings, root, n_folds, num_workers, tta)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_detector(root, device)
    tables = [eval_tables] if isinstance(eval_tables, pd.DataFrame) else list(eval_tables)
    for table in tables:
        predict_maps(model, table, maps, device, num_workers, tta)
    return maps


def run_folds_parallel(todo, gpus, train_table, settings, root, n_folds, num_workers, tta=False):
    """Detectors in waves of `gpus` processes, one per GPU. Progress = finished epochs (their log.csv) + maps made."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait

    maps = maps_folder(root, tta)
    folds = patient_folds(train_table.pid, n_folds, settings["seed"])
    fold_files = [f for k in todo if k != FULL for f in train_table[train_table.pid.isin(folds[k])].file]

    def epochs_done():
        logs = [job_dir(root, job) / "log.csv" for job in todo]
        return (sum(len(pd.read_csv(p)) for p in logs if p.exists())
                + sum(map_file(maps, f).exists() for f in fold_files))

    pool = ProcessPoolExecutor(gpus, mp_context=mp.get_context("spawn"))     # CUDA cannot be used after fork
    try:
        with tqdm(total=len(todo) * settings["epochs"] + len(fold_files),
                  desc="detector folds (epochs + maps)") as bar:
            for start in range(0, len(todo), gpus):
                wave = [pool.submit(fold_worker, k, i, train_table, settings, root, n_folds, num_workers, tta)
                        for i, k in enumerate(todo[start:start + gpus])]
                while True:
                    finished, _ = wait(wave, timeout=30)
                    bar.update(epochs_done() - bar.n)
                    if len(finished) == len(wave):
                        break
                for future in wave:
                    future.result()                     # raise a worker's error here
    except BaseException:                               # stopped in the notebook or a fold failed: stop all GPUs
        for process in list(pool._processes.values()):
            process.terminate()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# Judging
def score_maps(table, maps_dir, thresholds=(0.3, 0.5, 0.7)):
    """
        One row per lesion and threshold, inside the 96^3 window the heatmap head sees:
            found           the tracked lesion has at least one voxel above the threshold
            covered         share of the tracked lesion's voxels above the threshold
            all_found       share of all lesions in the window that are marked
            false_alarms    marked blobs that touch no lesion
            dice            Dice of the marked voxels vs all lesions in the window
            lesion_mm       diameter of the tracked lesion (sphere of the same volume)
    """
    from scipy import ndimage

    rows = []
    for r in tqdm(table.itertuples(), total=len(table), desc="scoring maps"):
        labels = np.load(r.file)[CropKey.FU_LAB][WINDOW]
        prob = load_map(maps_dir, r.file)[WINDOW]
        target = labels == r.lesion_id
        others = [l for l in np.unique(labels) if l > 0]
        for thr in thresholds:
            marked = prob >= thr
            blobs, n = ndimage.label(marked)
            on_lesion = len(set(np.unique(blobs[labels > 0])) - {0})
            any_lesion = labels > 0
            rows.append({
                "lesion": f"{r.pid}_{r.lesion_id}", "pid": r.pid, "organ": r.organ, "threshold": thr,
                "found": bool(marked[target].any()) if target.any() else np.nan,
                "covered": float(marked[target].mean()) if target.any() else np.nan,
                "all_found": float(np.mean([marked[labels == l].any() for l in others])) if others else np.nan,
                "false_alarms": n - on_lesion,
                "dice": 2 * (marked & any_lesion).sum() / max(marked.sum() + any_lesion.sum(), 1),
                "lesion_mm": float((6 * target.sum() / np.pi) ** (1 / 3)),
            })
    return pd.DataFrame(rows)


def detector_summary(scores, threshold):
    """Per organ (and lesion size) at one threshold: how often the tracked lesion is marked, false alarms per crop."""
    s = scores[scores.threshold == threshold].copy()
    s["size"] = np.where(s.lesion_mm < 10, "lesion < 10 mm", "lesion >= 10 mm")

    def one(g):
        return pd.Series({
            "lesions": len(g),
            "tracked lesion marked %": 100 * g.found.mean(),
            "voxels marked %": 100 * g.covered.mean(),
            "all lesions marked %": 100 * g.all_found.mean(),
            "false alarms per crop": g.false_alarms.mean(),
            "crops without false alarm %": 100 * (g.false_alarms == 0).mean(),
            "Dice": g.dice.mean(),
        })

    parts = [one(s).rename("ALL").to_frame().T,
             s.groupby("size").apply(one),
             s.groupby("organ").apply(one)]
    return pd.concat(parts).round(1)
