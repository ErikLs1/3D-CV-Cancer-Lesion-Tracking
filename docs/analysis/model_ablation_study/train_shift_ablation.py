import os
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from lesion_tracking.configuration import CKPT_PATH, LEVELS
from lesion_tracking.crop_keys import CropKey
from lesion_tracking.model.encoder import NNFoundationEncoder
from lesion_tracking.model.heatmap import HeatmapHead
from lesion_tracking.model.matching import template_maps
from lesion_tracking.training import train as training
from lesion_tracking.training.evaluation import final_predictions, results_table
from lesion_tracking.training.detector import map_file

variant = sys.argv[1]
assert variant in ["shift_control", "no_shift"]
assert variant in [
    "shift_control",
    "no_shift",
    "baseline",
    "no_detector",
    "no_template",
    "no_mask_loss",
    "no_fu_features",
]

root = Path(os.environ["LESION_TRACKING_PROJECT"])
cache = root / "crops/e0ea922d94"
maps = root / "detector/v3_ce566380/head_maps_tta"

config = json.loads(
    (root / "runs/test_run_20261123_164118/config.json").read_text()
)

config["run_name"] = variant
config["lesion_map"]["maps"] = str(maps)

if variant == "no_mask_loss":
    config["mask_weight"] = 0.0

np.random.seed(config["seed"])
torch.manual_seed(config["seed"])
torch.backends.cudnn.benchmark = True

device = torch.device("cuda")
assert torch.cuda.is_available()

run_dir = root / "runs" / (
    f"ablation_{variant}_{datetime.now():%Y%m%d_%H%M%S}"
)
run_dir.mkdir(parents=True, exist_ok=False)

(run_dir / "config.json").write_text(
    json.dumps(config, indent=2)
)

def load_table(split):
    table = pd.read_pickle(cache / f"{split}_table.pkl")
    table = table.reset_index(drop=True)
    table["file"] = table.file.map(
        lambda f: str(cache / Path(f).name)
    )
    for f in table.file:
        assert Path(f).exists(), f
        assert Path(map_file(maps, f)).exists(), f
    return table

train_set = load_table("train")
val_set = load_table("val")

assert len(train_set) == 1953

train_set = train_set[
    train_set.target.map(
        lambda t: training.has_valid_window(t, 0)
    )
].reset_index(drop=True)

assert len(train_set) == 1951

if variant == "no_shift":
    config["max_shift_mm"] = 0

(run_dir / "config.json").write_text(
    json.dumps(config, indent=2)
)
assert len(val_set) == 182

assert not set(train_set.pid) & set(val_set.pid)

assert all(
    training.has_valid_window(t, config["max_shift_mm"])
    for t in train_set.target
)

original_run_model = training.run_model

def ablation_run_model(encoder, model, batch):
    fu_feats = encoder(batch[CropKey.FU_CT])

    if variant == "no_template":
        sims = [torch.zeros_like(f[:, :1]) for f in fu_feats]
    else:
        sims = template_maps(
            encoder(batch[CropKey.BL_CT]), fu_feats
        )

    lesion_map = batch.get(CropKey.LESION_MAP)

    if variant == "no_detector":
        lesion_map = torch.zeros_like(lesion_map)

    if variant == "no_fu_features":
        fu_feats = [torch.zeros_like(f) for f in fu_feats]

    return model(
        fu_feats,
        sims,
        batch[CropKey.START_VOXEL],
        lesion_map,
    )

if variant in [
    "no_detector", "no_template", "no_fu_features"
]:
    training.run_model = ablation_run_model

val_loader = training.make_loader(
    training.CropDataset(val_set, False, config),
    config,
)

encoder = NNFoundationEncoder(
    LEVELS, CKPT_PATH, device, half=True
)

model = HeatmapHead(
    dropout=config["dropout"],
    lesion_map=True,
).to(device)

check_set = train_set.sample(
    min(len(train_set), len(val_set)),
    random_state=config["seed"],
).reset_index(drop=True)

train_loader = training.make_loader(
    training.CropDataset(train_set, True, config),
    config,
    shuffle=True,
)

check_loader = training.make_loader(
    training.CropDataset(check_set, False, config),
    config,
)

print("Variant:", variant, flush=True)
print("Output:", run_dir, flush=True)
print("Train:", len(train_set), flush=True)
print("Validation:", len(val_set), flush=True)
print("Config:", config, flush=True)

training.train(
    encoder, model,
    train_loader, val_loader, val_set,
    check_loader, check_set,
    config, run_dir,
)

model.load_state_dict(
    torch.load(
        run_dir / "best_model.pt",
        map_location=device,
        weights_only=True,
    )
)

final = final_predictions(
    encoder, model, val_loader, val_set, config
)

results = results_table(
    final, val_set.edge_mm, config["min_edge_mm"]
)

final.to_csv(
    run_dir / "validation_predictions.csv",
    index=False,
)
results.to_csv(run_dir / "results_by_group.csv")

print(results.to_string())
print("ABLATION COMPLETED", flush=True)
