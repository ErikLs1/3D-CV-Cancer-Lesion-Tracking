"""
    The click on the baseline lesion. The dataset gives the exact lesion centre; to test real clicks it can be moved:
        "centre" - the exact centre
        "inner"  - a random voxel of the inner part of the lesion (optimistic)
        "random" - a random voxel anywhere in the lesion, often near its edge (pessimistic)
"""

import zlib

import numpy as np
import pandas as pd
from scipy import ndimage

from ..helpers import get_ct_scan_path, load_NIfTI_volume


def inner_voxels(voxels, spacing):
    """Voxels of the inner part of a lesion: at least half as deep (mm from its edge) as its deepest voxel."""
    lo = voxels.min(0) - 1
    box = np.zeros(voxels.max(0) - lo + 2, dtype=bool)
    box[tuple((voxels - lo).T)] = True
    depth = ndimage.distance_transform_edt(box, sampling=spacing)[tuple((voxels - lo).T)]
    return voxels[depth >= depth.max() / 2]


def random_lesion_voxel(pid, img_bl, lesion_id, seed, inner=False):
    """A random voxel index of the baseline lesion mask (same seed, same voxel); None if the mask is empty."""
    labels, _, _, spacing = load_NIfTI_volume(get_ct_scan_path(pid, "BL", img_bl, "mask"))
    voxels = np.argwhere(labels == lesion_id)
    if len(voxels) == 0:
        return None
    if inner:
        voxels = inner_voxels(voxels, spacing)
    rng = np.random.default_rng([seed, zlib.crc32(f"{pid}_{lesion_id}".encode())])
    return voxels[rng.integers(len(voxels))].astype(float)


def set_clicks(table, settings):
    """Column 'bl' becomes the click; the centre is kept in 'bl_centre', the distance to it in 'click_offset_mm'."""
    table["bl_centre"] = table["bl"].copy()
    if settings["click"] == "centre":
        table["click_offset_mm"] = 0.0
        return
    if settings["click"] not in ("inner", "random"):
        raise ValueError(f"unknown click setting {settings['click']!r} (use 'centre', 'inner' or 'random')")

    clicks, offsets, last_scan = [], [], None
    for r in table.itertuples():
        if (r.pid, r.img_bl) != last_scan:      # keep only one mask in memory
            load_NIfTI_volume.cache_clear()
            last_scan = (r.pid, r.img_bl)
        click = random_lesion_voxel(r.pid, r.img_bl, r.lesion_id, settings["click_seed"], settings["click"] == "inner")
        if click is None:
            click = np.asarray(r.bl, dtype=float)
        spacing = load_NIfTI_volume(get_ct_scan_path(r.pid, "BL", r.img_bl, "mask"))[3]
        clicks.append(click)
        offsets.append(float(np.linalg.norm((click - np.asarray(r.bl)) * spacing)))
    table["bl"] = pd.Series(clicks, index=table.index, dtype=object)
    table["click_offset_mm"] = offsets
    load_NIfTI_volume.cache_clear()
