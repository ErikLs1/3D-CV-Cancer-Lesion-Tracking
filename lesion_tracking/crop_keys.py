"""
    Names of the arrays in the cached crop files and in the dataset items.
"""

from enum import Enum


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
            start_voxel          start point inside the 96^3 window
            fu_mask              0/1 mask of THIS lesion in the follow-up window
            lesion_map           detector's lesion probability in the window (0..1)
    """
    BL_CT = "bl_ct"
    BL_MASK = "bl_mask"
    BL_STATS = "bl_stats"
    FU_CT = "fu_ct"
    FU_LAB = "fu_lab"
    FU_STATS = "fu_stats"
    TARGET = "target"
    INDEX = "index"
    START_VOXEL = "start_voxel"
    FU_MASK = "fu_mask"
    LESION_MAP = "lesion_map"
