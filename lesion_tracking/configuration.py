"""
    Settings of the final model. Changing a value here changes the results (and usually the cache folders).
    What was tried and why these values were chosen: docs/analysis/.
"""

import os
from pathlib import Path

# Paths (set LESION_TRACKING_PROJECT to use a local copy of the data)
PROJECT = Path(os.environ.get("LESION_TRACKING_PROJECT", "/gpfs/helios/home/lihhats/longitudinal_ct_project"))
INPUTS_DIR = PROJECT / "inputsTr"
TARGETS_DIR = PROJECT / "targetsTr"
SPLIT_FILE = PROJECT / "data_split.json"
RUNS_DIR = PROJECT / "runs"
CROPS_DIR = PROJECT / "crops"

TS_DIR = PROJECT / "totalseg_1.5mm"    # TotalSegmentator organ masks (full 1.5 mm model)

# Prerequisites (see README.md)
CKPT_PATH = PROJECT / "nnFoundationCNN" / "checkpoint_final.pth"
TOTALSEG_CMD = Path.home() / ".local" / "bin" / "TotalSegmentator"

# Crop geometry
VOXEL_MM = 1.0          # crops are resampled to 1 mm voxels
INPUT_SIZE = 96         # baseline crop and the follow-up window the model sees (96^3)
FU_STORED = 128         # stored follow-up crop, so the training window can be shifted
CSV_OFFSET = 0.5        # the CSV coordinates are voxel index + 0.5

# Model geometry
LEVELS = [1, 2, 3, 4]                   # encoder stages used
LEVEL_CHANNELS = [64, 128, 256, 320]    # their channel counts
PATCH = {1: 7, 2: 5, 3: 5, 4: 3}        # template size (feature cells) per stage
OUT_SIZE = 48                           # heatmap: 48^3 cells of 2 mm
REFINE_CELLS = 1                        # read-out: peak + weighted mean of the 3x3x3 cells around it

# Derived values (do not edit)
CENTRE = (INPUT_SIZE - 1) / 2
STORED_MARGIN = (FU_STORED - INPUT_SIZE) // 2
CELL_MM = INPUT_SIZE / OUT_SIZE * VOXEL_MM

# Landmark start point (preprocessing/landmark_registration.py): organ centres as landmarks; a lesion inside an organ
# moves as much as that organ
LANDMARK_REGISTRATION = {
    # Which organs count as landmarks
    "min_volume_ml": 1.0,          # at least this big
    "edge_voxels": 2,              # at least this far from the scan border
    "max_volume_change": 0.4,      # volume changes at most 40 % between the scans

    # Fit of all landmarks (lesions outside a host organ)
    "outlier_mm": 15,              # landmarks missing the fit by more than this are dropped
    "local_sigma_mm": 80,          # landmarks near the lesion count more
    "min_landmarks": 8,            # fewer -> fit only a shift, not shift + rotation + scaling

    # Moving with the organ the lesion sits in
    "start_method": "host_organ",
    "host_radius_mm": 5,           # how far around the lesion centre the organ is looked up
    "host_organs": [               # TotalSegmentator labels
        1,                          # spleen
        2, 3,                       # kidney right, left
        5,                          # liver
        7,                          # pancreas
        8, 9,                       # adrenal gland right, left
        10, 11, 12, 13, 14,         # lung lobes: upper left, lower left, upper right, middle right, lower right
    ],
}

# Deformable registration start point (preprocessing/registration.py): the pretrained uniGradICON network registers a
# cube around the lesion, started from the landmark point. Changing roi_mm, ct_window or io_* means a new run
# (~10 h on 4-5 GPUs).
DEFORMABLE_REGISTRATION = {
    "roi_mm": 192,                  # cube size; 175^3 voxels -> 1.1 mm
    "ct_window": [-1000, 1000],     # HU scaled to 0..1 (the window uniGradICON was trained with)
    "io_iterations": 50,            # instance optimisation steps (~80 s per registration on a V100)
    "io_lr": 2e-5,
    "share_mm": 40,                 # lesions of one scan pair this close share one registration (0 = never)
    "weights": PROJECT / "unigradicon" / "Step_2_final.trch",   # downloaded on first use
}

# Lesion detector (training/detector.py): marks every lesion in the follow-up crop; its map is an input of the head.
# The folder is dir / "<name>_<hash of every other setting>" (v3_ce566380 for the final model).
LESION_DETECTOR = {
    "name": "v3",                   # folder name prefix (third detector version, aimed at small lesions)
    "dir": PROJECT / "detector",
    "pretrained": True,             # start from the nnFoundation U-Net, then train all of it
    "patch": 96,                    # random 96^3 patch of the 128^3 follow-up crop per step
    "epochs": 40,
    "steps_per_epoch": 500,
    "batch_size": 2,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "tune_share": 0.1,              # share of training patients held out to pick the best epoch
    "seed": 0,
    "small_mm": 10,                 # a lesion < 10 mm (sphere of the same volume) counts as small
    "small_crop_weight": 3.0,       # crops with a small lesion are drawn 3x as often
    "small_patch_share": 0.5,       # half of their patches contain a small lesion
    "lesion_loss": 0.5,             # extra loss: mean over lesions of (1 - mean probability on the lesion)
    "select": "lesion_f1",          # best epoch by lesion F1 on the held-out patients
}

# Cache folders are named by a hash of these (preprocessing/crops.py): start points + uniGradICON results, and crops
START_SETTINGS = {**LANDMARK_REGISTRATION, "totalseg": "1.5mm"}
CROP_SETTINGS = {**START_SETTINGS, "unigradicon": {   # the key name is part of the crop folder's hash: keep it
    k: DEFORMABLE_REGISTRATION[k] for k in ("roi_mm", "ct_window", "io_iterations", "io_lr")}}

# Patients left out because the dataset lists them as corrupted (https://autopet-iv.grand-challenge.org/dataset/)
EXCLUDED_PATIENTS = {
    "01161aaa0b", "0e51011a4c", "65cfedc125", "7ef605fc8d", "8d3bba7425", "e165421110", "ebf11048b1",
}
