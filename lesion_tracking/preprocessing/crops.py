"""
    Crops: cut the CT around each lesion once and save it (one .npz per lesion).

    1. Baseline: 96 mm cube centred on the lesion.
    2. Follow-up: 128 mm cube centred on the start point, so the 96 mm training window can be shifted inside it.
    3. Saved in HU with the lesion masks and the true follow-up centre; normalised when loaded (normalisation.py).
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from tqdm.auto import tqdm

from ..configuration import CROPS_DIR, CSV_OFFSET, FU_STORED, INPUT_SIZE, VOXEL_MM
from ..crop_keys import CropKey
from ..helpers import get_ct_scan_path, load_NIfTI_volume


# You will need to change them so that crops and registration points are taken from correct place.
RENAMED = {
    "24afc0f7e5": "2a3829c310",     # START_SETTINGS
    "3980d755b4": "e0ea922d94",     # CROP_SETTINGS
}


def crop_cache_dir(landmark_settings):
    """Cache folder for the crops, named by a hash of the start point and crop settings (same settings = same folder)."""
    settings = {"landmark_registration": landmark_settings, "voxel_mm": VOXEL_MM, "input_size": INPUT_SIZE,
                "fu_stored": FU_STORED, "csv_offset": CSV_OFFSET}
    key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    folder = CROPS_DIR / RENAMED.get(key, key)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "settings.json").exists():
        (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    return folder


def resample_crop(volume, center, spacing, size, order, fill, step_mm=VOXEL_MM):
    """size^3 values of `volume`, step_mm apart along the scan's own voxel axes, centred on `center` (voxel index).
    order: 1 = linear, 0 = nearest neighbour. Outside the scan: `fill`."""
    offsets_mm = (np.arange(size) - (size - 1) / 2) * step_mm
    grid = np.meshgrid(*[center[a] + offsets_mm / spacing[a] for a in range(3)], indexing="ij")
    return ndimage.map_coordinates(volume, grid, order=order, mode="constant", cval=fill, output=np.float32)


def hu_crop(path, center, size, step_mm=VOXEL_MM):
    """CT crop in HU (float32, linear interpolation); outside the scan is air (-1024 HU)."""
    raw, slope, inter, spacing = load_NIfTI_volume(path)
    crop = resample_crop(raw, center, spacing, size, order=1, fill=(-1024 - inter) / slope, step_mm=step_mm)
    return crop * slope + inter


def ct_crop_hu(path, center, size):
    """CT crop in HU (int16), the scan's voxel size and [mean, std] HU of the whole scan."""
    raw, slope, inter, spacing = load_NIfTI_volume(path)
    crop_hu = np.clip(np.rint(hu_crop(path, center, size)), -1024, 3071).astype(np.int16)

    whole_scan_hu = raw[::4, ::4, ::2].astype(np.float32) * slope + inter
    scan_stats = np.array([whole_scan_hu.mean(), whole_scan_hu.std()], dtype=np.float32)
    return crop_hu, spacing, scan_stats


def label_crop(path, center, size):
    """Label crop (nearest neighbour, outside the scan = 0)."""
    raw, _, _, spacing = load_NIfTI_volume(path)
    return resample_crop(raw, center, spacing, size, order=0, fill=0).astype(np.int16)


def crop_path(row, cache_dir):
    """Where the crops of one lesion are saved."""
    return cache_dir / f"{row.pid}_{row.lesion_id:03d}.npz"


def cache_lesion(row, cache_dir):
    """Cut and save the crops of one lesion (a row of the lesion table), unless the file already exists."""
    path = crop_path(row, cache_dir)
    if path.exists():
        return path

    bl_scan = get_ct_scan_path(row.pid, "BL", row.img_bl)
    bl_mask = get_ct_scan_path(row.pid, "BL", row.img_bl, "mask")
    fu_scan = get_ct_scan_path(row.pid, "FU", row.img_fu)
    fu_mask = get_ct_scan_path(row.pid, "FU", row.img_fu, "mask")

    # Baseline: centred on the lesion
    bl_ct, _, bl_stats = ct_crop_hu(bl_scan, row.bl, INPUT_SIZE)
    bl_labels = label_crop(bl_mask, row.bl, INPUT_SIZE)

    # Follow-up: centred on the start point
    fu_ct, fu_spacing, fu_stats = ct_crop_hu(fu_scan, row.start, FU_STORED)
    fu_labels = label_crop(fu_mask, row.start, FU_STORED)

    # The true follow-up centre, as a voxel index of the stored crop
    offset_mm = (row.fu - row.start) * fu_spacing
    target = (FU_STORED - 1) / 2 + offset_mm / VOXEL_MM

    # Temporary name first, so an interrupted write never leaves a file that looks finished
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **{
        CropKey.BL_CT.value: bl_ct,
        CropKey.BL_MASK.value: (bl_labels == row.lesion_id).astype(np.uint8),
        CropKey.BL_STATS.value: bl_stats,
        CropKey.FU_CT.value: fu_ct,
        CropKey.FU_LAB.value: fu_labels,
        CropKey.FU_STATS.value: fu_stats,
        CropKey.TARGET.value: target.astype(np.float32),
    })
    tmp.rename(path)
    return path


def cache_patient(rows, cache_dir):
    """All missing lesions of one patient in one process, so each scan is read from disk once."""
    for row in rows:
        cache_lesion(row, cache_dir)
    load_NIfTI_volume.cache_clear()          # free the scans before this worker takes the next patient
    return len(rows)


def cache_lesions(table, cache_dir, desc="crops", workers=1):
    """
        cache_lesion() for every row (existing files are skipped); adds the columns 'file' and 'target' to `table`.
        workers > 1: patients in parallel processes (about 2-4 GB RAM each).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = [SimpleNamespace(**row._asdict()) for row in table.itertuples()]   # plain objects: can go to processes

    # Missing lesions, grouped by patient
    todo = {}
    for row in rows:
        if not crop_path(row, cache_dir).exists():
            todo.setdefault(row.pid, []).append(row)

    with tqdm(total=len(rows), initial=len(rows) - sum(map(len, todo.values())), desc=desc) as bar:
        if workers <= 1:
            for patient_rows in todo.values():
                bar.update(cache_patient(patient_rows, cache_dir))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                running = [pool.submit(cache_patient, patient_rows, cache_dir) for patient_rows in todo.values()]
                try:
                    for done in as_completed(running):
                        bar.update(done.result())
                except BrokenProcessPool:
                    raise RuntimeError(
                        f"A crop worker was killed, most likely out of memory (each worker needs about 2-4 GB). "
                        f"Run again with fewer workers (now {workers}). Crops that were already saved are kept."
                    ) from None

    files = [crop_path(row, cache_dir) for row in rows]
    table["file"] = files
    table["target"] = [np.load(file)[CropKey.TARGET] for file in files]
    load_NIfTI_volume.cache_clear()
