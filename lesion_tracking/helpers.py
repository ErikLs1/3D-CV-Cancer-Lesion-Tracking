"""
    Helper functions used all over the project.
"""

from functools import lru_cache

import nibabel as nib
import numpy as np
from tqdm.auto import tqdm

from .configuration import CSV_OFFSET, INPUTS_DIR, TARGETS_DIR, TS_DIR

# File names
def nifti_path(path):
    """The .nii.gz path, or the uncompressed .nii next to it if only that exists (some local copies are uncompressed)."""
    unzipped = path.with_suffix("")
    return unzipped if not path.exists() and unzipped.exists() else path


def get_ct_scan_path(pid, phase, img_id, kind="img"):
    """CT scan (kind "img") or lesion mask (kind "mask"; follow-up masks are in TARGETS_DIR)."""
    folder = TARGETS_DIR if (phase == "FU" and kind == "mask") else INPUTS_DIR
    return nifti_path(folder / f"{pid}_{phase}_{kind}_{img_id:02d}.nii.gz")


def get_segmented_images_path(pid, phase, img_id):
    """TotalSegmentator organ mask of a scan."""
    return nifti_path(TS_DIR / f"{pid}_{phase}_img_{img_id:02d}.nii.gz")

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
def load_NIfTI_volume(path):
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


# Running on several GPUs
def run_on_gpus(jobs, gpus, total, progress, desc, poll_s):
    """
        Run jobs = [(function, kwargs)], each in its own process, `gpus` at a time (in waves); the i-th job of a wave
        gets gpu=i. One progress bar: total steps, progress() = steps done so far, read every poll_s seconds.
        A failed job or a stop in the notebook stops all processes (what they saved so far stays on disk).
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait

    pool = ProcessPoolExecutor(gpus, mp_context=mp.get_context("spawn"))     # CUDA cannot be used after fork
    try:
        with tqdm(total=total, desc=desc) as bar:
            for start in range(0, len(jobs), gpus):
                wave = [pool.submit(function, **kwargs, gpu=i)
                        for i, (function, kwargs) in enumerate(jobs[start:start + gpus])]
                while True:
                    finished, _ = wait(wave, timeout=poll_s)
                    bar.update(progress() - bar.n)
                    if len(finished) == len(wave):
                        break
                for future in wave:
                    future.result()                     # raise a job's error here
    except BaseException:
        for process in list(pool._processes.values()):
            process.terminate()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
