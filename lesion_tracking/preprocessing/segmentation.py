"""
    TotalSegmentator - finds and classifies organs in a CT scan. We turn every organ mask ino a 
    landmard (organ center), which is later used to predict the movement of the lesion and it's approximate location.
"""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import nibabel as nib
import numpy as np
from scipy import ndimage

from ..configuration import TS_DIR

def run_segmentator(scan, ts_cmd, ts_device="gpu", out_dir=TS_DIR):
    """
        Takes and secgments one CT scan at a time. Saves one mask per scand where every voxel contains the number of its organ.
    """
    tmp = out_dir / f"tmp_{scan.name}"
    log = out_dir / f"tmp_{scan.name}.log"

    command = [
        str(ts_cmd), "-i", 
        str(scan), "-o", str(tmp), 
        "--ml", "--fast", "-q", 
        "-d", ts_device,
        "-nr", "2", "-ns", "1"
    ]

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
        raise RuntimeError(f"TotalSegmentator failed on {scan.name}:\n{log.read_text()[-2000:]}")
    tmp.rename(out_dir / scan.name)
    log.unlink()


def segment_scans(scans, ts_cmd, ts_device="gpu", out_dir=TS_DIR, workers=1):
    """Segment every scan that has no mask in out_dir yet"""

    out_dir.mkdir(exist_ok=True)
    todo = [scan for scan in scans if not (out_dir / scan.name).exists()]

    if todo:
        assert ts_cmd.exists(), f"TotalSegmentator not found at {ts_cmd}: set TOTALSEG_CMD (see README.md)"
    
    print(f"TotalSegmentator: {len(scans)} scans needed, {len(todo)} still to segment")
    start = time.time()

    # Paralel segmentation (uses 4 workers and speeds up the execution but 4 times)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(run_segmentator, scan, ts_cmd, ts_device, out_dir): scan for scan in todo}

        for i, done in enumerate(as_completed(running), 1):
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
    cache = mask_path.with_name(mask_path.name.replace(".nii.gz", ".landmarks.json"))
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