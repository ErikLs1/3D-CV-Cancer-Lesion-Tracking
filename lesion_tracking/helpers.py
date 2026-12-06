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
    """The .nii.gz path, or the uncompressed .nii file next to it if only that one exists."""
    unzipped = path.with_suffix("")
    return unzipped if not path.exists() and unzipped.exists() else path


def get_ct_scan_path(pid, phase, img_id, kind="img"):
    """Path of a CT scan (kind="img") or of its lesion mask (kind="mask")."""
    folder = TARGETS_DIR if (phase == "FU" and kind == "mask") else INPUTS_DIR
    return nifti_path(folder / f"{pid}_{phase}_{kind}_{img_id:02d}.nii.gz")


def get_segmented_images_path(pid, phase, img_id):
    """TotalSegmentator organ mask of a scan."""
    return nifti_path(TS_DIR / f"{pid}_{phase}_img_{img_id:02d}.nii.gz")


# Reading scans
@lru_cache(maxsize=None)
def get_NIfTI_file_header(path):
    """Read only the header of a scan. Returns its shape, voxel size (mm) and affine (voxel index to scanner mm)."""
    img = nib.load(str(path))
    return np.array(img.shape[:3]), nib.affines.voxel_sizes(img.affine), img.affine


@lru_cache(maxsize=4)
def load_NIfTI_volume(path):
    """
        Read a scan's voxels as stored on disk (usually int16, to save memory).
        Returns raw, slope, inter and the voxel size; the HU values are raw * slope + inter.
    """
    img = nib.load(str(path))
    raw = np.asarray(img.dataobj.get_unscaled())
    slope = img.dataobj.slope if np.isfinite(img.dataobj.slope) else 1.0
    inter = img.dataobj.inter if np.isfinite(img.dataobj.inter) else 0.0
    return raw, slope, inter, nib.affines.voxel_sizes(img.affine)


# Coordinates
def parse_coordinate(value):
    """Turn a CSV coordinate like '304.7 367.5 181.1' into a voxel index. None if it is missing or broken."""
    try:
        numbers = [float(x) for x in str(value).strip("[]()").replace(",", " ").split()]
    except ValueError:
        return None
    return np.array(numbers) - CSV_OFFSET if len(numbers) == 3 else None


def voxel_to_mm(path, index):
    """Voxel index in the scan at `path` -> scanner mm."""
    return nib.affines.apply_affine(get_NIfTI_file_header(path)[2], index)


def mm_to_voxel(path, point_mm):
    """Scanner mm to a voxel index of the scan at `path`. The result can be fractional or outside the scan."""
    return nib.affines.apply_affine(np.linalg.inv(get_NIfTI_file_header(path)[2]), point_mm)


def distance_to_scan_edge_mm(path, index):
    """Distance (mm) from a voxel index to the nearest border of the scan (negative if outside)."""
    shape, spacing, _ = get_NIfTI_file_header(path)
    return float(np.min(np.minimum(index, shape - 1 - index) * spacing))


# Metrics
def cpm(errors, mm):
    """Share of lesions (%) whose error is at most `mm`."""
    return 100 * (np.asarray(errors) <= mm).mean()


# Running on several GPUs
def run_on_gpus(jobs, gpus, total, progress, desc, poll_s):
    """
        Run every job (function, kwargs) in its own process, `gpus` at a time, each on its own GPU.
        One progress bar shows progress(), the steps done so far. If one job fails, all are stopped.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait

    pool = ProcessPoolExecutor(gpus, mp_context=mp.get_context("spawn"))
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
                    future.result()
    except BaseException:
        for process in list(pool._processes.values()):
            process.terminate()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
