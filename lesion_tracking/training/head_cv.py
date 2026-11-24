"""
    Cross-validation of the heatmap head: an honest prediction for every TRAINING lesion, to measure on ~1950 lesions
    instead of the 182 validation lesions (which can only show changes of ~6 hit points).

    This is for measuring, not for picking a model: none of the 5 fold heads is used afterwards. The model we use stays
    the head trained on all training patients (the main run, e.g. main-27 = v2).

    Same 5 patient folds as the detector (detector.patient_folds with the detector's seed), so every training lesion
    already has an out-of-fold map (det_dir/head_maps). Head k:
        trained on the lesions of the other 4 folds (their out-of-fold maps), exactly like the main run,
        best epoch picked on the validation patients (as in the main run; fold k is never looked at while training),
        then predicts the lesions of fold k (window centred on the start point, as on validation).
    Neither the head nor the detector that made a fold-k map has seen the fold-k patients.

    Output in root/fold<k>/: log.csv and best_model.pt (from train()), oof_predictions.csv (one row per fold-k lesion,
    columns as evaluate()) and heatmaps.npz (softmax heatmap per lesion, for trying other ways of reading the point).
    A fold whose oof_predictions.csv exists is skipped, so running again continues; a fold with the file 'trained'
    (training finished) only predicts again.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ..configuration import CKPT_PATH, LEVELS
from .detector import patient_folds


def fold_dir(root, k):
    return Path(root) / f"fold{k}"


def train_fold(k, gpu, train_table, val_table, config, root, folds, num_workers):
    """Head k on one GPU: train without fold k (epoch picked on validation), then predict fold k."""
    from ..model.encoder import NNFoundationEncoder
    from ..model.heatmap import HeatmapHead
    from .train import CropDataset, evaluate, make_loader, train

    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    out = fold_dir(root, k)
    out.mkdir(parents=True, exist_ok=True)
    held_out = train_table.pid.isin(folds[k]).values
    fit, fold = train_table[~held_out].reset_index(drop=True), train_table[held_out].reset_index(drop=True)
    config = {**config, "num_workers": num_workers}
    (out / "config.json").write_text(json.dumps(
        {**config, "fold": k, "fold_patients": sorted(folds[k])}, indent=2, default=str))

    check = fit.sample(min(len(fit), len(val_table)), random_state=config["seed"]).reset_index(drop=True)
    fit_loader = make_loader(CropDataset(fit, True, config), config, shuffle=True)
    val_loader = make_loader(CropDataset(val_table, False, config), config)
    check_loader = make_loader(CropDataset(check, False, config), config)
    fold_loader = make_loader(CropDataset(fold, False, config), config)

    encoder = NNFoundationEncoder(LEVELS, CKPT_PATH, device, half=True)
    model = HeatmapHead(dropout=config["dropout"], lesion_map=config.get("lesion_map") is not None).to(device)
    print(f"head fold {k}: training on {len(fit)} lesions ({fit.pid.nunique()} patients), predicting {len(fold)} "
          f"({fold.pid.nunique()} patients)", flush=True)
    if not (out / "trained").exists():           # a fold that finished training but failed later is not retrained
        train(encoder, model, fit_loader, val_loader, val_table, check_loader, check, config, out)
        (out / "trained").touch()

    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device, weights_only=True))
    heatmaps = {}
    _, preds = evaluate(encoder, model, fold_loader, fold, config["sigma_mm"], config.get("mask_weight", 0.0),
                        heatmaps=heatmaps)
    np.savez_compressed(out / "heatmaps.npz", **heatmaps)
    preds.assign(fold=k).to_csv(out / "oof_predictions.part.csv", index=False)
    (out / "oof_predictions.part.csv").replace(out / "oof_predictions.csv")     # written last = fold finished
    return k


def head_cv(train_table, val_table, config, root, detector_seed, n_folds=5, gpus=None, num_workers=4):
    """
        Train the fold heads that are still missing (one process per GPU, in waves) and return the out-of-fold
        predictions of all training lesions (one table, column 'fold').
        train_table / val_table: as in the main notebook (crops cached, lesion_map maps in config).
        detector_seed: the seed the detector folds were made with (DETECTORS[...]["seed"]) -> same folds.
    """
    root = Path(root)
    folds = patient_folds(train_table.pid, n_folds, detector_seed)
    todo = [k for k in range(n_folds) if not (fold_dir(root, k) / "oof_predictions.csv").exists()]
    gpus = max(1, min(gpus or torch.cuda.device_count() or 1, max(len(todo), 1)))
    print(f"head folds: {n_folds - len(todo)} of {n_folds} done, {len(todo)} to train on {gpus} GPU(s) in "
          f"{-(-len(todo) // gpus)} wave(s) (~{config['epochs'] * 2.5:.0f} min per wave on a V100)")

    if gpus == 1:
        for k in todo:
            train_fold(k, 0, train_table, val_table, config, root, folds, num_workers)
    elif todo:
        run_parallel(todo, gpus, train_table, val_table, config, root, folds, num_workers)

    return pd.concat([pd.read_csv(fold_dir(root, k) / "oof_predictions.csv") for k in range(n_folds)],
                     ignore_index=True)


def run_parallel(todo, gpus, train_table, val_table, config, root, folds, num_workers):
    """Fold heads in waves of `gpus` processes. Progress = finished epochs, read from their log.csv."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait

    def epochs_done():
        logs = [fold_dir(root, k) / "log.csv" for k in todo]
        return sum(len(pd.read_csv(p)) for p in logs if p.exists())

    pool = ProcessPoolExecutor(gpus, mp_context=mp.get_context("spawn"))     # CUDA cannot be used after fork
    try:
        with tqdm(total=len(todo) * config["epochs"], desc="head folds (epochs)") as bar:
            for start in range(0, len(todo), gpus):
                wave = [pool.submit(train_fold, k, i, train_table, val_table, config, root, folds, num_workers)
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


def load_heatmaps(root, n_folds=5):
    """{lesion: softmax heatmap (48^3, float16, ~0.2 MB each)} of all out-of-fold predictions."""
    out = {}
    for k in range(n_folds):
        with np.load(fold_dir(root, k) / "heatmaps.npz") as f:
            out.update({name: f[name] for name in f.files})
    return out
