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
CROPS_DIR = PROJECT / "cache_crops" 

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
    "min_volume_ml": 1.0,
    "edge_voxels": 2,
    "max_volume_change": 0.4,
    "outlier_mm": 15,
    "local_sigma_mm": 80,
    "min_landmarks": 8,
}

# Patients to leave out. Listed as corrupted by the autoPET/CT IV organisers ("will be corrected soon");
# what is wrong is not stated. Source: https://autopet-iv.grand-challenge.org/dataset/ (checked 2026-11-02)
EXCLUDED_PATIENTS = {
    "01161aaa0b", "0e51011a4c", "65cfedc125", "7ef605fc8d", "8d3bba7425", "e165421110", "ebf11048b1",
}

# Prerequisites (See README.md)
CKPT_PATH = PROJECT / "nnFoundationCNN" / "checkpoint_final.pth"
TOTALSEG_CMD = Path.home() / ".local" / "bin" / "TotalSegmentator"

# Names of columns and arrays
class CSVCol(str, Enum):
    """Column names in the given per-patient lesion CSV files."""
    PATIENT = "pid"
    LESION_ID = "lesion_id"
    ORGAN = "lesion_type"
    IMG_BL = "img_id_bl"                    # which baseline scan of the patient
    IMG_FU = "img_id_fu"                    # which follow-up scan
    COG_BL = "cog_bl"                       # lesion centre in the baseline scan
    COG_FU = "cog_fu"                       # lesion centre in the follow-up scan (the answer)
    COG_PROPAGATED = "cog_propagated"       # the dataset's registration of cog_bl into the follow-up
    TOPOLOGY = "topology_class"             # we only use "UNCHANGED" (no split / merge / new / gone)
    LINKING_UNCLEAR = "linking_unclear"


class CropKey(str, Enum):
    """Names of the arrays in one cached crop file (<pid>_<lesion>.npz) and in one dataset item."""
    BL_CT = "bl_ct"                         # baseline CT crop in HU, 96^3, lesion in the middle
    BL_MASK = "bl_mask"                     # baseline mask of this lesion (0/1)
    BL_STATS = "bl_stats"                   # [mean, std] HU of the whole baseline scan
    FU_CT = "fu_ct"                         # follow-up CT crop in HU, 128^3, start point in the middle
    FU_LAB = "fu_lab"                       # follow-up lesion labels (all lesions), 128^3
    FU_STATS = "fu_stats"                   # [mean, std] HU of the whole follow-up scan
    TARGET = "target"                       # true follow-up lesion centre, voxel index in the stored crop
    INDEX = "index"                         # dataset item only: row in the lesion table
    REG_VOXEL = "registration_voxel"        # dataset item only: start point inside the 96^3 window