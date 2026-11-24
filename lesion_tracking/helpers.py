"""
    Helper functions used all over the project.
"""

from functools import lru_cache

import nibabel as nib
import numpy as np

from .configuration import CSV_OFFSET, INPUTS_DIR, TARGETS_DIR, TS_DIR

# File names
def get_ct_scan_path(pid, phase, img_id, kind="img"):
    folder = TARGETS_DIR if (phase == "FU" and kind == "mask") else INPUTS_DIR
    path = folder / f"{pid}_{phase}_{kind}_{img_id:02d}.nii.gz"
    unzipped = path.with_suffix("")                      # ".nii": some local copies are stored uncompressed
    return unzipped if not path.exists() and unzipped.exists() else path


def get_segmented_images_path(pid, phase, img_id):
    path = TS_DIR / f"{pid}_{phase}_img_{img_id:02d}.nii.gz"
    unzipped = path.with_suffix("")
    return unzipped if not path.exists() and unzipped.exists() else path

# Reading scans
@lru_cache(maxsize=None)
def get_NIfTI_file_header(path):
    """
    Read only the NIfTI header (https://brainder.org/2012/09/23/the-nifti-file-format/).
    Returns: shape (voxels), voxel size (mm per axis), affine (voxel index -> scanner mm).
    """
    img = nib.load(str(path))
    return np.array(img.shape[:3]), nib.affines.voxel_sizes(img.affine), img.affine

@lru_cache(maxsize=4)
def load_NIfTI_volume(path): # or ct volume??
    """Voxel data as stored on disk, plus how to turn it into real values: HU = raw * slope + inter.
    Kept unscaled (usually int16) to save memory; returns (raw, slope, inter, voxel size in mm)."""
    img = nib.load(str(path))
    raw = np.asarray(img.dataobj.get_unscaled())
    slope = img.dataobj.slope if np.isfinite(img.dataobj.slope) else 1.0
    inter = img.dataobj.inter if np.isfinite(img.dataobj.inter) else 0.0
    return raw, slope, inter, nib.affines.voxel_sizes(img.affine)

# Coordinates
def parse_coordinate(value):
    """'304.7 367.5 181.1' from a CSV -> numpy voxel index (CSV_OFFSET removed). None if missing or broken."""
    try:
        numbers = [float(x) for x in str(value).strip("[]()").replace(",", " ").split()]
    except ValueError:
        return None
    return np.array(numbers) - CSV_OFFSET if len(numbers) == 3 else None

def voxel_to_mm(path, index):
    """Voxel index in the scan at `path` -> scanner mm."""
    return nib.affines.apply_affine(get_NIfTI_file_header(path)[2], index)

def mm_to_voxel(path, point_mm):
    """Scanner mm -> voxel index in the scan at `path` (may be fractional or outside the scan)."""
    return nib.affines.apply_affine(np.linalg.inv(get_NIfTI_file_header(path)[2]), point_mm)


def distance_to_scan_edge_mm(path, index):
    """How far a voxel index is from the nearest border of the scan at `path`, in mm (negative = outside)."""
    shape, spacing, _ = get_NIfTI_file_header(path)
    return float(np.min(np.minimum(index, shape - 1 - index) * spacing))



# Errors and metrics
def error_mm(table, column):
    """Per lesion and per axis: offset (mm) between a follow-up point column of `table` and the true centre."""
    spacing = [get_NIfTI_file_header(get_ct_scan_path(r.pid, "FU", r.img_fu))[1] for r in table.itertuples()]
    return np.stack([(point - r.fu) * sp for point, r, sp in zip(table[column], table.itertuples(), spacing)])


def cpm(errors, mm):
    """Share of lesions (%) whose error is at most `mm`."""
    return 100 * (np.asarray(errors) <= mm).mean()

