"""
    TotalSegmentator - finds and classifies organs in a CT scan. We turn every organ mask ino a 
    landmard (organ center), which is later used to predict the movement of the lesion and it's approximate location.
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

from ..configuration import TOTALSEG_FAST, TS_DIR
from ..helpers import load_NIfTI_volume, mm_to_voxel

def run_segmentator(scan, ts_cmd, ts_device="gpu", out_dir=TS_DIR, task=None):
    """
        Takes and secgments one CT scan at a time. Saves one mask per scand where every voxel contains the number of its organ.
        task: a TotalSegmentator subtask (e.g. "liver_vessels" -> liver_vessels + liver_tumor, Apache-2.0). A subtask
        is saved as a FOLDER named like the scan, one <class>.nii.gz per class (no label-number guessing).
    """
    tmp = out_dir / f"tmp_{scan.name}"
    log = out_dir / f"tmp_{scan.name}.log"
    target = out_dir / scan.name
    if target.exists():                      # finished meanwhile (e.g. by a still-running earlier cell)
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
        "-nr", "2", "-ns", "1"
    ]
    if task:
        command += ["-ta", task]
    else:
        command.append("--ml")               # one multi-label file for the organ landmarks
        if TOTALSEG_FAST:
            command.append("--fast")         # 3 mm model; without it TotalSegmentator uses the full 1.5 mm model

    # TotalSegmentator runs on its own Python, so remove our Python settings
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}

    # Write output to a log file
    with open(log, "w") as out:
        result = subprocess.run(command,
                                stdout=out, 
                                stderr=subprocess.STDOUT, 
                                stdin=subprocess.DEVNULL, 
                                env=env)
        
    if result.returncode != 0 or not tmp.exists():
        # A negative exit code means the process was killed; -9 (SIGKILL) with an empty log is almost always
        # the out-of-memory killer: fewer workers or more RAM.
        reason = " (killed - most likely out of memory)" if result.returncode == -9 else ""
        raise RuntimeError(f"TotalSegmentator failed on {scan.name}, exit code {result.returncode}{reason}:\n"
                           f"{log.read_text()[-2000:]}")
    if target.exists():                      # another run finished the same scan first: keep its result
        shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()
    else:
        tmp.rename(target)
    log.unlink(missing_ok=True)


def segment_scans(scans, ts_cmd, ts_device="gpu", out_dir=TS_DIR, workers=1, task=None):
    """Segment every scan that has no mask in out_dir yet (task: see run_segmentator; use its own out_dir)"""

    out_dir.mkdir(exist_ok=True)
    todo = [scan for scan in scans if not (out_dir / scan.name).exists()]

    if todo:
        assert ts_cmd.exists(), f"TotalSegmentator not found at {ts_cmd}: set TOTALSEG_CMD (see README.md)"
    
    print(f"TotalSegmentator: {len(scans)} scans needed, {len(todo)} still to segment")
    start = time.time()
    if not todo:
        print("Segmentation done: all masks ready", flush=True)
        return

    # First scan alone: on a fresh machine TotalSegmentator downloads its model weights on the first run, and
    # parallel runs would all download into the same zip file and corrupt it ("File is not a zip file").
    run_segmentator(todo[0], ts_cmd, ts_device, out_dir, task)
    print(f"  1/{len(todo)} {todo[0].name} ({time.time() - start:.0f} s)", flush=True)

    # Paralel segmentation (uses 4 workers and speeds up the execution but 4 times)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(run_segmentator, scan, ts_cmd, ts_device, out_dir, task): scan for scan in todo[1:]}

        for i, done in enumerate(as_completed(running), 2):
            if done.exception():
                for future in running:
                    future.cancel()                   # do not start the scans still waiting in the queue
                raise done.exception()
            print(f"  {i}/{len(todo)} {running[done].name} ({time.time() - start:.0f} s)", flush=True)

    print(f"Segmentation done: all {len(scans)} masks ready ({time.time() - start:.0f} s)", flush=True)

def distance_to_border(box, shape):
    """How many voxels a bounding box is away from the nearest scan border"""
    distances = []
    for axis_slice, size in zip(box, shape):
        distances.append(axis_slice.start)           # space before the box
        distances.append(size - axis_slice.stop)     # space after the box
    return min(distances)

def compute_landmarks(mask_path):
    """Compute {organ number: [x, y, z (centre, scanner mm), volume (ml), border distance (voxels)]}."""
    img = nib.load(str(mask_path))
    labels = np.asarray(img.dataobj)
    voxel_ml = abs(np.linalg.det(img.affine[:3, :3])) / 1000

    table = {}
    boxes = ndimage.find_objects(labels)  # Bounding box of every organ
    for organ, box in enumerate(boxes, start=1):
        if box is None: # Organ is not in scan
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
    """
        Save computed landmark next to created mask so it is computed only once.
    """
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
        Skips organs that we do not trust a.k smaller than min_volume_ml and organs closer than edge_voxels to the scan border.
    """
    trusted = {}
    for organ, (x, y, z, volume_ml, border) in landmark_table(mask_path).items():
        if volume_ml >= min_volume_ml and border >= edge_voxels:
            trusted[int(organ)] = (np.array([x, y, z]), volume_ml)
    return trusted

def host_organ(mask_path, lesion_mm, radius_mm):
    """
        Which organ the lesion sits in: the most common organ label within radius_mm of the lesion centre.
        Returns the TotalSegmentator label number, or None if there is no organ around the lesion (e.g. a lymph node).

        We look at a small sphere and not only at the centre voxel, because TotalSegmentator labels healthy tissue:
        the lesion itself is often a hole (label 0) inside the organ mask.
    """
    labels, _, _, spacing = load_NIfTI_volume(mask_path)
    centre = mm_to_voxel(mask_path, lesion_mm)              # lesion centre as a voxel index of the mask

    # A box around the lesion that is just big enough to hold the sphere (cut at the scan border)
    reach = np.ceil(radius_mm / spacing).astype(int)        # sphere radius in voxels, per axis
    lo = np.maximum(np.round(centre).astype(int) - reach, 0)
    hi = np.minimum(np.round(centre).astype(int) + reach + 1, labels.shape)
    if np.any(lo >= hi):                                    # the lesion is outside the scan
        return None
    box = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    # Keep only the voxels of the box that are inside the sphere (distances in mm)
    axes_mm = [(np.arange(l, h) - c) * s for l, h, c, s in zip(lo, hi, centre, spacing)]
    dx, dy, dz = np.meshgrid(*axes_mm, indexing="ij")
    in_sphere = dx ** 2 + dy ** 2 + dz ** 2 <= radius_mm ** 2

    # Most common organ in the sphere, ignoring the background (label 0)
    organs = box[in_sphere].astype(np.int64)
    organs = organs[organs > 0]
    if organs.size == 0:
        return None
    return int(np.bincount(organs).argmax())
