"""
    Contains fixed experiment settings. Any changes here could affect the final model performance. Changes allowed only for experimentation.
"""

from enum import Enum
from pathlib import Path

# Paths
PROJECT = Path("/gpfs/helios/home/lihhats/longitudinal_ct_project")
INPUTS_DIR = PROJECT / "inputsTr"
TARGETS_DIR = PROJECT / "targetsTr"
SPLIT_FILE = PROJECT / "data_split.json"
TS_DIR = PROJECT / "totalseg" 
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
REFINE_CELLS = 3 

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
    "skip_organs": [10, 11, 12, 13, 14],   # lesions in these organs keep the old start point since the precision was already good without regsitration
    
    # The search
    "transform": "rigid",           # Looks for shift + rotation
    "step_mm": 2.0,                 # sample spacing of the boxes
    "fixed_mm": 80,                 # baseline box around the lesion
    "moving_mm": 128,               # follow-up box around the start point (larger: the lesion may be up to ~24 mm off)
    "hu_range": [-300, 300],        # Compare only soft tissues

    # Which voxels are compared
    "lesion_margin_mm": 6,          # lesions + this margin are left out of the match (they change between scans)
    "organ_margin_mm": 10,          # in an organ: use the organ + this margin only
    "min_mask_voxels": 500,         # fewer usable voxels -> keep the old start point
    
    # Safety checks
    "sampling": 0.3,                # share of mask voxels used per optimiser step (speed)
    "max_correction_mm": 25,        # larger corrections are not trusted -> keep the old start point
}

# Everything the start points are made with. The crop folder name is a hash of this, so changing any setting above
# creates a new folder with new crops.
START_SETTINGS = {**LANDMARK_REGISTRATION, "local": LOCAL_REGISTRATION}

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