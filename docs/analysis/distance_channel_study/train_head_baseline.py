def display(obj):
    print(obj)



import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lesion_tracking.configuration import (
    CKPT_PATH, CROP_SETTINGS, DETECTORS, LEVELS, RUNS_DIR, START_FROM, START_SETTINGS, STORED_MARGIN, TOTALSEG_CMD,
    TS_DIR, UNIGRADICON,
)
from lesion_tracking.preprocessing.dataset import add_edge_distance, collect_lesions, take
from lesion_tracking.preprocessing.segmentation import segment_scans
from lesion_tracking.preprocessing.landmark_registration import add_start_points, needed_scans
from lesion_tracking.preprocessing.crops import cache_lesions, crop_cache_dir
from lesion_tracking.preprocessing.unigradicon_start import use_unigradicon_start
from lesion_tracking.preprocessing.normalisation import load_or_compute_ct_fingerprint
from lesion_tracking.model.encoder import NNFoundationEncoder
from lesion_tracking.model.heatmap import HeatmapHead
from lesion_tracking.training.train import CropDataset, has_valid_window, inside, make_loader, train
from lesion_tracking.training.checks import check_data, check_model
from lesion_tracking.training.detector import (
    detector_dir, detector_maps_for_head, detector_summary, load_detector, maps_folder, predict_maps, score_maps,
)
from lesion_tracking.training.evaluation import (
    final_comparison, final_predictions, paired_comparison, patient_bootstrap, results_table, start_point_quality,
)
from lesion_tracking.analysis.plots import plot_examples, plot_learning_curves

TRAIN = True                                           # False: use FINAL_RUN's model; True: train a new head
FINAL_RUN = Path(os.environ.get("FINAL_RUN", str(RUNS_DIR / "test_run_20261123_164118")))
BASELINE_RUN = Path(os.environ.get("BASELINE_RUN", str(RUNS_DIR / "eval_20261128_201516" / "baseline_v6")))

config = {
    # Run
    "run_name": "retrained_baseline",
    "seed": 0,

    # Data
    "organs": None,
    "n_train": None,
    "n_val": None,
    "min_edge_mm": 10,      # training only: drop lesions whose start point is closer than this to the scan edge

    # Training
    "epochs": 10,
    "batch_size": 4,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.1,
    "patience": 8,
    "num_workers": 8,

    # What the model learns
    "max_shift_mm": 16,     # the training window is shifted at random by up to this much
    "sigma_mm": 2.0,        # width of the target around the true centre (4 -> 2 mm: hit +13 points)
    "mask_weight": 1.0,     # 1 = heatmap target only inside the lesion mask, 0 = plain Gaussian
    "normalization": "scan_zscore",     # nnunet_ct was worse
    # Extra input: lesion probability map from our own detector (training/detector.py, configuration.DETECTORS).
    # Training lesions get out-of-fold maps, validation / test the detector trained on all training patients; no masks
    # at use time. tta = mean over 8 mirrored inputs. v3 + tta = final model (val 84.6, CV 88.9). None = no map.
    "lesion_map": {"maps": "detector", "detector": "v3", "tta": True},
}
if not TRAIN:       # exactly the settings the final model was trained with
    config = json.loads((FINAL_RUN / "config.json").read_text())
    config["lesion_map"]["maps"] = "detector"           # resolved below, so the data may live in another folder

np.random.seed(config["seed"])
torch.manual_seed(config["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True  # input size never changes: let the GPU pick its fastest method once

run_dir = RUNS_DIR / f'{config["run_name"] if TRAIN else "eval"}_{datetime.now():%Y%m%d_%H%M%S}'
run_dir.mkdir(parents=True, exist_ok=False)
(run_dir / "pictures").mkdir()
model_dir = run_dir if TRAIN else FINAL_RUN  # where best_model.pt is (written by training, or the final model)
start_dir = crop_cache_dir(START_SETTINGS)   # landmark + local registration start points and the uniGradICON results
cache_dir = crop_cache_dir(CROP_SETTINGS)    # crops, cut around the start point chosen by START_FROM
DETECTOR = DETECTORS[(config["lesion_map"] or {}).get("detector", "v3")]
det_dir = detector_dir(DETECTOR, cache_dir)  # lesion detector, its folds and maps
if (config["lesion_map"] or {}).get("maps") == "detector":
    config["lesion_map"]["maps"] = str(maps_folder(det_dir, config["lesion_map"].get("tta", False)))
(run_dir / "config.json").write_text(json.dumps(config, indent=2))
print(f"{'Training a new head' if TRAIN else f'Final model: {FINAL_RUN}'} | outputs: {run_dir} | device: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
print(f"Start points: {start_dir}\nCrop cache: {cache_dir} (centred on: {START_FROM})")

lesions = collect_lesions(config["organs"])
if lesions.empty:
    raise ValueError("No usable lesions; check data paths and splits")
train_set = take(lesions[lesions.split == "train"], config["n_train"], config["seed"])
val_set = take(lesions[lesions.split == "val"], config["n_val"], config["seed"])
if not TRAIN:
    train_set = train_set.iloc[:0]           # the final model needs no training lesions
if (TRAIN and train_set.empty) or val_set.empty:
    raise ValueError("No training or validation lesions")
print(f"train {len(train_set)} lesions ({train_set.pid.nunique()} patients) | "
      f"val {len(val_set)} lesions ({val_set.pid.nunique()} patients)")
print(f"test {(lesions.split == 'test').sum()} lesions ({lesions[lesions.split == 'test'].pid.nunique()} patients): "
      f"locked, only used by the test cell at the end")

def tables():
    return {name: t for name, t in (("train", train_set), ("val", val_set)) if not t.empty}

# start point of every follow-up crop, from TotalSegmentator landmarks (masks and landmarks are cached in TS_DIR)
segment_scans(needed_scans(*tables().values()), TOTALSEG_CMD, "gpu" if torch.cuda.is_available() else "cpu", TS_DIR,
              workers=1)
for table in tables().values():
    add_start_points(table, START_SETTINGS, cache_file=start_dir / "start_points.json")   # computed once per folder
# uniGradICON: deformable registration from the landmark point (results saved in start_dir; missing lesions are
# registered first). The landmark + local registration point stays in 'start_landmarks'.
if START_FROM == "unigradicon":
    for name, table in tables().items():
        kept = use_unigradicon_start(table, start_dir, UNIGRADICON)
        print(f"{name}: start point = uniGradICON ({kept} lesions kept the local registration point: uniGradICON failed)")
for table in tables().values():
    add_edge_distance(table)

if TRAIN:   # training only: drop lesions whose start point is at the scan edge (the lesion is probably not in the scan)
    at_edge = train_set.edge_mm < config["min_edge_mm"]
    print(f"training lesions removed (start point < {config['min_edge_mm']} mm from the scan edge): "
          f"{at_edge.sum()}/{len(train_set)}")
    train_set = train_set[~at_edge].reset_index(drop=True)

for table in tables().values():
    cache_lesions(table, cache_dir, workers=8)          # parallel processes, about 2-4 GB RAM each
if TRAIN:
    usable = [has_valid_window(t, config["max_shift_mm"]) for t in train_set.target]
    print(f"training lesions usable (a valid window exists): {sum(usable)}/{len(train_set)}")
    train_set = train_set[usable].reset_index(drop=True)
print(f"validation lesions whose true centre is inside the model's window: "
      f"{sum(inside(t - STORED_MARGIN) for t in val_set.target)}/{len(val_set)} (the others count as misses)")

both = pd.concat(list(tables().values()))
start_columns = ["start"] + (["start_landmarks"] if "start_landmarks" in both else [])
both[["pid", "lesion_id", "split", "start_method", *start_columns, "official_reg"]].to_csv(
    run_dir / "start_points.csv", index=False)
methods = {f"start point ({START_FROM})": "start"}
if "start_landmarks" in both:
    methods["landmarks + local reg"] = "start_landmarks"
methods["official registration"] = "official_reg"       # comparison only, never an input
display(start_point_quality(train_set, val_set, methods))

# TRAIN = True: the head learns from the detector's real mistakes, so every training lesion gets its map from one of 5
# fold detectors trained without that patient. Missing detectors are trained, one per GPU (v3: 40 epochs, ~1 h 45 min
# on 6 V100s); finished ones are kept, so running again continues.
TTA = config["lesion_map"].get("tta", False)
print(f"Detector folder: {det_dir}")
if TRAIN:
    head_maps = detector_maps_for_head(train_set, val_set, DETECTOR, det_dir, n_folds=5, tta=TTA)
else:
    head_maps = maps_folder(det_dir, TTA)
    predict_maps(load_detector(det_dir, device), val_set, head_maps, device, num_workers=config["num_workers"], tta=TTA)
for folder in [det_dir, *sorted(det_dir.glob("fold*"))]:
    if (folder / "log.csv").exists():
        det_log = pd.read_csv(folder / "log.csv")
        best = det_log.loc[det_log["tune_f1" if "tune_f1" in det_log else "tune_dice"].idxmax()]
        print(f"{folder.name:>12}: best epoch {int(best.epoch)}/{len(det_log)}, held-out Dice {best.tune_dice:.3f}"
              + (f", lesions found {best.tune_recall:.3f}, F1 {best.tune_f1:.3f}" if "tune_f1" in det_log else ""))

det_scores = score_maps(val_set, head_maps)
det_scores.to_csv(run_dir / "detector_scores_val.csv", index=False)
print("\nValidation, a voxel counts as marked if its lesion probability >= 0.5")
display(detector_summary(det_scores, 0.5))

fingerprint = (
    load_or_compute_ct_fingerprint(train_set.file, model_dir / "ct_intensity_fingerprint.json")   # training lesions only
    if config["normalization"] == "nnunet_ct" else None
)
val_loader = make_loader(CropDataset(val_set, False, config, fingerprint), config)
encoder = NNFoundationEncoder(LEVELS, CKPT_PATH, device, half=True)   # float16 on the GPU: about 2x faster, same results
model = HeatmapHead(dropout=config["dropout"], lesion_map=config.get("lesion_map") is not None).to(device)
print(f"trainable heatmap head: {sum(p.numel() for p in model.parameters()) / 1e3:.0f} k parameters\n")

if TRAIN:
    if len(train_set) < config["batch_size"]:
        raise ValueError("Reduce batch_size or increase n_train")
    check_set = train_set.sample(min(len(train_set), len(val_set)), random_state=config["seed"]).reset_index(drop=True)
    train_loader = make_loader(CropDataset(train_set, True, config, fingerprint), config, shuffle=True)
    check_loader = make_loader(CropDataset(check_set, False, config, fingerprint), config)
    check_data(train_set, val_set, train_set, config, fingerprint)
    check_model(encoder, model, next(iter(train_loader)), config)

if TRAIN:
    log = train(encoder, model, train_loader, val_loader, val_set, check_loader, check_set, config, run_dir)
    plot_learning_curves(log, run_dir / "learning_curves.png")
else:
    print(f"TRAIN = False: using the final model in {FINAL_RUN}")

model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device, weights_only=True))
final = final_predictions(encoder, model, val_loader, val_set, config)
results = results_table(final, val_set.edge_mm, config["min_edge_mm"])
comparison = final_comparison(val_set, final)
bootstrap = patient_bootstrap(final, seed=config["seed"])

final.to_csv(run_dir / "validation_predictions.csv", index=False)
results.to_csv(run_dir / "results_by_group.csv")
comparison.to_csv(run_dir / "comparison.csv")
bootstrap.to_csv(run_dir / "patient_bootstrap.csv")

print(f"{len(val_set)} validation lesions ({val_set.pid.nunique()} patients) | "
      f"model hit rate (inside the lesion mask): {100 * final.hit.mean():.1f}%")
print("Validation by group:")
display(results)
print("Comparison to official registration:")
display(comparison.round(1))
print("Patient bootstrap (if the 95% interval does not include 0, the improvement is unlikely to be luck):")
display(bootstrap)

# Same validation lesions: main-9, the head without the detector map (A), vs this model (B). Each lesion is compared
# with itself and patients are resampled, so this sees smaller differences than comparing two summary tables.
if (BASELINE_RUN / "validation_predictions.csv").exists():
    display(paired_comparison(pd.read_csv(BASELINE_RUN / "validation_predictions.csv"), final, seed=config["seed"]))
start_good = final.registration_mm <= 10
print(f"start <= 10 mm: hit {100 * final.hit[start_good].mean():.1f}% ({start_good.sum()}) | "
      f"start > 10 mm: hit {100 * final.hit[~start_good].mean():.1f}% ({(~start_good).sum()})")