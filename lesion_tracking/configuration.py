"""
    Contains fixed experiment settings. Any changes here could affect the final model performance. Changes allowed only for experimentation.
"""

import os
from enum import Enum
from pathlib import Path

# Paths (set LESION_TRACKING_PROJECT to use a local copy of the data, e.g. for the demo app)
PROJECT = Path(os.environ.get("LESION_TRACKING_PROJECT", "/gpfs/helios/home/lihhats/longitudinal_ct_project"))
INPUTS_DIR = PROJECT / "inputsTr"
TARGETS_DIR = PROJECT / "targetsTr"
SPLIT_FILE = PROJECT / "data_split.json"
# TotalSegmentator resolution: True = "--fast" 3 mm model (old masks), False = full 1.5 mm model (slower, more GPU memory).
# Each gets its own mask folder, so switching never mixes masks; restart the notebook kernel after changing it.
TOTALSEG_FAST = False
TS_DIR = PROJECT / ("totalseg" if TOTALSEG_FAST else "totalseg_1.5mm")
RUNS_DIR = PROJECT / "runs" 
CROPS_DIR = PROJECT / "crops"

# Crop Geometry
VOXEL_MM = 1.0
INPUT_SIZE = 96
FU_STORED = 128
CSV_OFFSET = 0.5

# Model Geometry
LEVELS = [1, 2, 3, 4]
LEVEL_CHANNELS = [64, 128, 256, 320]
PATCH = {1: 7, 2: 5, 3: 5, 4: 3} 
OUT_SIZE = 48 
# Read-out: heatmap peak + weighted mean of the cells around it (1 -> 3x3x3 cells, about +-2 mm). Head CV on 1953
# training lesions (cv.ipynb, 2026-11-23): 3 (7^3, +-6 mm) 82.4 % hit -> 1 83.8 % (+1.4, CI 0.5..2.3); 0 (peak only)
# 79.4. Wider windows pull the point off small lesions.
REFINE_CELLS = 1

# Derived values (do not edit)
CENTRE = (INPUT_SIZE - 1) / 2 
STORED_MARGIN = (FU_STORED - INPUT_SIZE) // 2
CELL_MM = INPUT_SIZE / OUT_SIZE * VOXEL_MM

# Helps to understand where the lesion should be in the follow-up
LANDMARK_REGISTRATION = {
    # Which organs count as landmarks
    "min_volume_ml": 1.0,          # Organ must be at least this big
    "edge_voxels": 2,              # Organ must be at least this far from the scan border
    "max_volume_change": 0.4,      # Organ volume may change at most 40% between the scans
    
    # Fitting the movement of all landmarks
    "outlier_mm": 15,              # landmarks missing the fit by more than this are droped
    "local_sigma_mm": 80,          # Organs near the lesion count more
    "min_landmarks": 8,            # fewer landmarks -> fit only a shift, not shift + rotation + scaling
    
    # Moving with the organ the lesion sits in
    "start_method": "host_organ",  # Move as much as the own organ
    "host_radius_mm": 5,           # how far around the lesion centre we look for the organ it sits in
    
    # Organs a lesion may move with (TotalSegmentator labels)
    "host_organs": [
        1,                          # spleen
        2, 3,                       # kidney right, left
        5,                          # liver
        7,                          # pancreas
        8, 9,                       # adrenal gland right, left
        10, 11, 12, 13, 14,         # lung lobes: upper left, lower left, upper right, middle right, lower right
    ],
}

# Refinment of the start point. Line up the CT around the lesion between the two scans
LOCAL_REGISTRATION = {
    # Which lessions are refined
    "only_host_organ": False,       # False = all lesions | True = only lesions that moved with their own organ
    "skip_organs": [],              # lesions in these organs keep the old start point (lungs were skipped before main-48)
    
    # The search
    "transform": "rigid",           # Looks for shift + rotation
    "step_mm": 2.0,                 # sample spacing of the boxes
    "fixed_mm": 80,                 # baseline box around the lesion
    "moving_mm": 128,               # follow-up box around the start point (larger: the lesion may be up to ~24 mm off)
    "hu_range": [-300, 300],        # Compare only soft tissues
    # Lung lesions (host = a lung lobe) are matched with a lung window instead: in [-300, 300] the lung is flat air
    # and only the vessels/airways (-1000..-300) show where the tissue moved. main-48, all 667 lung lesions:
    # within 10 mm 80.1 -> 87.4 %, median 4.4 -> 2.8 mm.
    "lung_organs": [10, 11, 12, 13, 14],
    "lung_hu_range": [-1000, 200],

    # Which voxels are compared
    "lesion_margin_mm": 6,          # lesions + this margin are left out of the match (they change between scans)
    "organ_margin_mm": 10,          # in an organ: use the organ + this margin only
    "min_mask_voxels": 500,         # fewer usable voxels -> keep the old start point
    
    # Safety checks
    "sampling": 0.3,                # share of mask voxels used per optimiser step (speed)
    "max_correction_mm": 25,        # larger corrections are not trusted -> keep the old start point
    "threads": 1,                   # SimpleITK threads: 1 = the same start point on every run (slower)
    # Tested and removed (no gain):
    #   main-3: acceptance margin that grows with the correction distance
    #   main-5: multi-start (local reg also from the whole-body affine fit and the organ bounding-box position, lowest
    #           Mattes MI wins): within 10 mm 80.4 -> 80.3; even the best candidate every time would give only 81.4
}

# uniGradICON (pretrained deformable registration, https://github.com/uncbiag/uniGradICON): starts from the landmark
# point (before local registration) and follows non-rigid motion. See preprocessing/unigradicon_start.py.
# main-8, all 2128 lesions: within 10 mm 80.4 -> 88.7 %, median 4.4 -> 2.2 mm, better for every organ.
# Changing these settings means a new uniGradICON run (~10 h on 4-5 GPUs); share_mm only changes the batching.
UNIGRADICON = {
    "roi_mm": 192,                  # cube cut around the lesion (BL) and the start point (FU); 175^3 voxels -> 1.1 mm
    "ct_window": [-1000, 1000],     # HU range scaled to 0..1 (the window uniGradICON was trained with)
    "io_iterations": 50,            # instance optimisation steps (the paper's setting, ~80 s per registration on a
                                    # V100, GPU-bound: more CPU workers do not help; 0 = network only, a few seconds)
    "io_lr": 2e-5,
    "share_mm": 40,                 # lesions of one scan pair this close (baseline) share one registration (0 = never)
    "weights": PROJECT / "unigradicon" / "Step_2_final.trch",   # downloaded there on first use
}
# Second pass (tested, no gain, not used): the follow-up cube is centred on the first pass result.
# main-10, all 2135 lesions, network only (io 0): within 10 mm 88.5 -> 87.0 %, median 2.2 -> 2.8 mm, val 76.4 -> 72.5;
# 25 lesions crossed into 10 mm, 58 were pushed out; > 16 mm misses 0 -> 2.4 % (they are not "half-way" moves that a
# second pass finishes: its large moves were wrong 73 % of the time). Kept so the result can be reproduced.
UNIGRADICON_PASS2 = {**UNIGRADICON, "io_iterations": 0, "after": "pass1"}

# Tested and removed (no gain): whole-scan uniGradICON (one registration per scan pair over the whole body, scans lined
# up head-feet by slice-intensity profiles, ~3 x 3 x 6 mm voxels). main-20, all 2135 lesions, 1 h on 6 GPUs:
# within 10 mm train 89.7 (cube) -> 81.7 (whole) = landmarks + local reg 81.7; val 76.4 -> 66.5; far misses
# (> 16 mm, train) median 21.0 -> 21.5; best of both (oracle) only +1.4 train / +3.8 val; profile alignment failed for
# some pairs (r down to -0.64).

# Tested and removed (no gain): LesionLocator (MIC-DKFZ, baseline mask tracked into the follow-up, fold 0).
# main-17, 182 val lesions: alone hit 47.3 vs main-9 72.0; LesionLocator first, else model 60.4; snapping the model's
# point onto its mask (<= 10 mm) 73.1 (CI -2.9..+6.4 = noise). Mask on the right lesion only 52 %; ~160 s per scan pair.

# Lesion detector (training/detector.py): marks every lesion in a follow-up crop, from the CT only. Trained on the
# training patients' lesion masks; its map is an extra input of the heatmap head (config "lesion_map").
# Oracle maps (main-20/21): all lesions marked hit 94.5, 60 % marked at random 78.0, none (main-9) 70.3.
# "name" and "dir" only name the folder (detector_dir); every other setting changes the folder's hash.
DETECTORS = {
    # main-23/25: val tracked lesion marked 81.8 % (lung 67.3, < 10 mm 69.6), 3.8 false alarms per crop; head on its
    # maps: hit 80.2 (main-9 70.3, paired +9.9, CI 2.2..18.6). Held-out Dice still rising at epoch 20.
    "v1": {
        "name": "v1",
        "pretrained": True,             # start from the nnFoundation U-Net (encoder and decoder), then train all of it
        "patch": 96,                    # random 96^3 patch of the 128^3 follow-up crop per training step
        "epochs": 20,
        "steps_per_epoch": 500,
        "batch_size": 2,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "tune_share": 0.1,              # share of training PATIENTS held out to pick the best epoch (val untouched)
        "seed": 0,
        "dir": PROJECT / "detector",
    },
}
# v2: the same, trained twice as long (aim: lung and lesions < 10 mm).
DETECTORS["v2"] = {**DETECTORS["v1"], "name": "v2", "epochs": 40}
# v3: v2 aimed at small lesions. On the training lesions' out-of-fold v2 maps only ~58 % of lesions < 10 mm are marked
# (>= 10 mm ~90 %), and most remaining near misses are unmarked small lesions.
# Result (main-34 + cv-3, 2026-11-23), ADOPTED: out-of-fold marked < 10 mm 58.3 -> 83.1 %, >= 10 mm 85.1 -> 90.5 %, false
# alarms per crop 2.6 -> 7.0 (failed that gate check, but the head copes: wrong lesion 3.7 -> 2.9 %). Head CV on 1953
# training lesions: hit 84.3 -> 88.9 % (+4.6, CI 3.2..6.0; 122 gained, 33 lost); val 83.0 -> 84.6.
DETECTORS["v3"] = {
    **DETECTORS["v2"], "name": "v3",
    "small_mm": 10,                 # a lesion < 10 mm (sphere of the same volume) counts as small
    "small_crop_weight": 3.0,       # crops with a small lesion are drawn 3x as often
    "small_patch_share": 0.5,       # half of their patches are placed so that a small lesion is inside
    "lesion_loss": 0.5,             # + 0.5 * mean over lesions of (1 - mean probability on the lesion)
    "select": "lesion_f1",          # best epoch: F1 of lesions found vs blobs on a lesion (held-out), not voxel Dice
}

# Which point the follow-up crop is centred on:
#   "unigradicon" - the uniGradICON point (falls back to the local registration point if it failed)
#   "local"       - landmarks + local registration (main-2 / main-6 crops)
START_FROM = "unigradicon"

# Everything the landmark + local registration start points are made with. Their folder (start_points.json and the
# uniGradICON results) is named by a hash of this.
# The 1.5 mm masks are only added to the key when used, so the old (fast) crop folders keep their names.
START_SETTINGS = {**LANDMARK_REGISTRATION, "local": LOCAL_REGISTRATION,
                  **({} if TOTALSEG_FAST else {"totalseg": "1.5mm"})}
# Everything the crops depend on. The crop folder name is a hash of this, so changing any setting above creates a new
# folder with new crops. With START_FROM = "local" it equals START_SETTINGS, so the old crop folders keep their names.
CROP_SETTINGS = START_SETTINGS if START_FROM == "local" else {
    **START_SETTINGS, "start_from": START_FROM,
    "unigradicon": {k: UNIGRADICON[k] for k in ("roi_mm", "ct_window", "io_iterations", "io_lr")},
}

# Patients that are left our since according to paper they are corrupted. 
# Source: https://autopet-iv.grand-challenge.org/dataset/ (checked 2026-11-02)
EXCLUDED_PATIENTS = {
    "01161aaa0b", "0e51011a4c", "65cfedc125", "7ef605fc8d", "8d3bba7425", "e165421110", "ebf11048b1",
}

# Prerequisites (See README.md)
CKPT_PATH = PROJECT / "nnFoundationCNN" / "checkpoint_final.pth"
TOTALSEG_CMD = Path.home() / ".local" / "bin" / "TotalSegmentator"

# Names of columns and arrays
class CSVCol(str, Enum):
    """
        Column names in the given per-patient lesion CSV files.
            pid               patient id
            lesion_id         lesion number (also its label in the lesion masks)
            lesion_type       organ of the lesion
            img_id_bl         which baseline scan of the patient
            img_id_fu         which follow-up scan
            cog_bl            lesion centre in the baseline scan
            cog_fu            lesion centre in the follow-up scan (the answer)
            cog_propagated    the dataset's registration of cog_bl into the follow-up (comparison only)
            topology_class    we only use "UNCHANGED" (no split / merge / new / gone)
            linking_unclear   "True" if the baseline - follow-up link is unsure (such lesions are skipped)
    """
    PATIENT = "pid"
    LESION_ID = "lesion_id"
    ORGAN = "lesion_type"
    IMG_BL = "img_id_bl"
    IMG_FU = "img_id_fu"
    COG_BL = "cog_bl"
    COG_FU = "cog_fu"
    COG_PROPAGATED = "cog_propagated"
    TOPOLOGY = "topology_class"
    LINKING_UNCLEAR = "linking_unclear"


class CropKey(str, Enum):
    """
        Names of the arrays in one cached crop file (<pid>_<lesion>.npz) and in one dataset item.
            bl_ct                baseline CT crop in HU, 96^3, lesion in the middle
            bl_mask              baseline mask of this lesion (0/1)
            bl_stats             [mean, std] HU of the whole baseline scan
            fu_ct                follow-up CT crop in HU, 128^3, start point in the middle
            fu_lab               follow-up lesion labels (all lesions), 128^3
            fu_stats             [mean, std] HU of the whole follow-up scan
            target               true follow-up lesion centre, voxel index in the stored crop
        Dataset item only:
            index                row in the lesion table
            registration_voxel   start point inside the 96^3 window
            fu_mask              0/1 mask of THIS lesion in the follow-up window
            lesion_map           0/1 map of all follow-up lesions in the window (only with config "lesion_map")
    """
    BL_CT = "bl_ct"
    BL_MASK = "bl_mask"
    BL_STATS = "bl_stats"
    FU_CT = "fu_ct"
    FU_LAB = "fu_lab"
    FU_STATS = "fu_stats"
    TARGET = "target"
    INDEX = "index"
    REG_VOXEL = "registration_voxel"
    FU_MASK = "fu_mask"
    LESION_MAP = "lesion_map"