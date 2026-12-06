"""
    TotalSegmentator: organ masks of every scan, turned into landmarks for the start point.

    1. TotalSegmentator labels the organs of a CT scan (one mask; every voxel holds its organ number).
    2. Every organ becomes a landmark: its centre (scanner mm) and volume, saved next to the mask.
    3. host_organ() finds the organ a lesion sits in.
"""

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import nibabel as nib
import numpy as np
from scipy import ndimage

from ..configuration import TS_DIR
from ..helpers import load_NIfTI_volume, mm_to_voxel


def run_segmentator(scan, ts_cmd, ts_device="gpu", out_dir=TS_DIR):
    """Segment one CT scan with the full 1.5 mm TotalSegmentator model -> out_dir/<scan name>."""
    tmp = out_dir / f"tmp_{scan.name}"
    log = out_dir / f"tmp_{scan.name}.log"
    target = out_dir / scan.name
    if target.exists():                      # finished meanwhile by another run
        return
    if tmp.is_dir():                         # left over from an interrupted run
        shutil.rmtree(tmp)
    elif tmp.exists():
        tmp.unlink()

    command = [
        str(ts_cmd), "-i",
        str(scan), "-o", str(tmp),
        "-q",
        "-d", ts_device,
        "-nr", "2", "-ns", "1",
        "--ml",                              # one mask file with all organ labels
    ]

    # TotalSegmentator runs on its own Python, so remove our Python settings
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}

    with open(log, "w") as out:
        result = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)

    if result.returncode != 0 or not tmp.exists():
        reason = " (killed - most likely out of memory)" if result.returncode == -9 else ""
        raise RuntimeError(f"TotalSegmentator failed on {scan.name}, exit code {result.returncode}{reason}:\n"
                           f"{log.read_text()[-2000:]}")
    if target.exists():                      # another run finished the same scan first: keep its result
        shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()
    else:
        tmp.rename(target)
    log.unlink(missing_ok=True)


def segment_scans(scans, ts_cmd, ts_device="gpu", out_dir=TS_DIR, workers=1):
    """Segment every scan that has no mask in out_dir yet."""
    out_dir.mkdir(exist_ok=True)
    todo = [scan for scan in scans if not (out_dir / scan.name).exists()]

    if todo:
        assert ts_cmd.exists(), f"TotalSegmentator not found at {ts_cmd}: set TOTALSEG_CMD (see README.md)"

    print(f"TotalSegmentator: {len(scans)} scans needed, {len(todo)} still to segment")
    start = time.time()
    if not todo:
        print("Segmentation done: all masks ready", flush=True)
        return

    # First scan alone: TotalSegmentator downloads its weights on the first run, parallel downloads corrupt them
    run_segmentator(todo[0], ts_cmd, ts_device, out_dir)
    print(f"  1/{len(todo)} {todo[0].name} ({time.time() - start:.0f} s)", flush=True)

    # The other scans, `workers` at a time (each run needs a lot of memory, so the notebook uses 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(run_segmentator, scan, ts_cmd, ts_device, out_dir): scan for scan in todo[1:]}

        for i, done in enumerate(as_completed(running), 2):
            if done.exception():
                for future in running:
                    future.cancel()                   # do not start the scans still waiting in the queue
                raise done.exception()
            print(f"  {i}/{len(todo)} {running[done].name} ({time.time() - start:.0f} s)", flush=True)

    print(f"Segmentation done: all {len(scans)} masks ready ({time.time() - start:.0f} s)", flush=True)


def distance_to_border(box, shape):
    """How many voxels a bounding box is away from the nearest scan border."""
    return min(min(axis_slice.start, size - axis_slice.stop) for axis_slice, size in zip(box, shape))


def compute_landmarks(mask_path):
    """Compute {organ number: [x, y, z (centre, scanner mm), volume (ml), border distance (voxels)]}."""
    img = nib.load(str(mask_path))
    labels = np.asarray(img.dataobj)
    voxel_ml = abs(np.linalg.det(img.affine[:3, :3])) / 1000

    table = {}
    for organ, box in enumerate(ndimage.find_objects(labels), start=1):      # bounding box of every organ
        if box is None:                                                    # organ not in the scan
            continue
        region = labels[box] == organ
        centre_in_box = np.array(ndimage.center_of_mass(region))
        centre = centre_in_box + [axis_slice.start for axis_slice in box]     # voxel index in the whole scan
        centre_mm = nib.affines.apply_affine(img.affine, centre)

        volume_ml = float(region.sum() * voxel_ml)
        border = distance_to_border(box, labels.shape)
        table[str(organ)] = centre_mm.tolist() + [volume_ml, border]
    return table


@lru_cache(maxsize=64)
def landmark_table(mask_path):
    """compute_landmarks(), saved next to the mask (<scan>.landmarks.json) so it runs once per scan."""
    stem = mask_path.name.removesuffix(".gz").removesuffix(".nii")       # works for .nii.gz and .nii
    cache = mask_path.with_name(stem + ".landmarks.json")
    if cache.exists():
        with open(cache) as f:
            return json.load(f)

    table = compute_landmarks(mask_path)
    with open(cache, "w") as f:
        json.dump(table, f)
    return table


def landmarks(mask_path, min_volume_ml, edge_voxels):
    """
        Organs we trust as landmarks: {organ number: (centre in scanner mm, volume in ml)}.
        Organs smaller than min_volume_ml or closer than edge_voxels to the scan border (probably cut off) are left out.
    """
    trusted = {}
    for organ, (x, y, z, volume_ml, border) in landmark_table(mask_path).items():
        if volume_ml >= min_volume_ml and border >= edge_voxels:
            trusted[int(organ)] = (np.array([x, y, z]), volume_ml)
    return trusted


def host_organ(mask_path, lesion_mm, radius_mm):
    """
        The organ the lesion sits in: the most common organ label within radius_mm of the lesion centre (None if none).
        A sphere and not the centre voxel, because the lesion itself is often a hole (label 0) in the organ mask.
    """
    labels, _, _, spacing = load_NIfTI_volume(mask_path)
    centre = mm_to_voxel(mask_path, lesion_mm)              # lesion centre as a voxel index of the mask

    # A box just big enough to hold the sphere (cut at the scan border)
    reach = np.ceil(radius_mm / spacing).astype(int)        # sphere radius in voxels, per axis
    lo = np.maximum(np.round(centre).astype(int) - reach, 0)
    hi = np.minimum(np.round(centre).astype(int) + reach + 1, labels.shape)
    if np.any(lo >= hi):                                    # the lesion is outside the scan
        return None
    box = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    # Voxels of the box inside the sphere
    axes_mm = [(np.arange(l, h) - c) * s for l, h, c, s in zip(lo, hi, centre, spacing)]
    dx, dy, dz = np.meshgrid(*axes_mm, indexing="ij")
    in_sphere = dx ** 2 + dy ** 2 + dz ** 2 <= radius_mm ** 2

    organs = box[in_sphere].astype(np.int64)
    organs = organs[organs > 0]
    if organs.size == 0:
        return None
    return int(np.bincount(organs).argmax())
