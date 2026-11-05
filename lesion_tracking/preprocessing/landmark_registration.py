"""
    Landmark registration tells us where is the baseline lesion is roughly located in the follow-up scan

    1. Take the organs found in both scans and their centeres are the landmarks.
    2. Fir a transform that moves the baseline centres onto the follow-up centres.
    3. Move the baseline lesion center with transform. The result is the start point for fu or the center of the fu crop the model searches in.
"""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..helpers import get_ct_scan_path, get_segmented_images_path, mm_to_voxel, voxel_to_mm
from .segmentation import landmarks

def matched_landmarks(pid, img_bl, img_fu, settings):
    """Centres (scanner mm) of the structures found in both scans: baseline (N, 3), follow-up (N, 3)."""
    bl = landmarks(get_segmented_images_path(pid, "BL", img_bl), settings["min_volume_ml"], settings["edge_voxels"])
    fu = landmarks(get_segmented_images_path(pid, "FU", img_fu), settings["min_volume_ml"], settings["edge_voxels"])

    bl_centres, fu_centres = [], []
    for organ, (bl_centre, bl_volume) in bl.items():
        if organ not in fu:
            continue
        fu_centre, fu_volume = fu[organ]
        volume_change = abs(fu_volume / bl_volume - 1)
        if volume_change <= settings["max_volume_change"]:
            bl_centres.append(bl_centre)
            fu_centres.append(fu_centre)

    return np.array(bl_centres).reshape(-1, 3), np.array(fu_centres).reshape(-1, 3)

def fit_transform(src, dst, kind, weights):
    """Weighted least squares, baseline mm -> follow-up mm, as a (4, 3) matrix.
    kind: 'translation' (shift only) or 'affine' (shift + rotation + scale)."""
    if kind == "translation":
        shift = np.average(dst - src, axis=0, weights=weights)
        return np.vstack([np.eye(3), shift])

    src_1 = np.hstack([src, np.ones((len(src), 1))])
    w = np.sqrt(weights)[:, None]
    A = np.linalg.lstsq(src_1 * w, dst * w, rcond=None)[0]
    return A

def apply_transform(A, points):
    """(N, 3) points -> (N, 3) transformed points."""
    points = np.atleast_2d(points)
    points_1 = np.hstack([points, np.ones((len(points), 1))])
    return points_1 @ A

def robust_transform(src, dst, kind, weights, settings):
    """Fit, drop landmarks that disagree with the others (a moved organ, a bad segmentation), refit.
    Returns the transform and which landmarks it was fitted on."""
    keep = np.ones(len(src), dtype=bool)
    for _ in range(3):
        A = fit_transform(src[keep], dst[keep], kind, weights[keep])
        used = keep

        miss_mm = np.linalg.norm(apply_transform(A, src) - dst, axis=1)      # how far each landmark misses
        limit_mm = max(settings["outlier_mm"], 3 * np.median(miss_mm[keep]))
        new_keep = miss_mm <= limit_mm

        too_few_left = new_keep.sum() < settings["min_landmarks"]
        nothing_changed = (new_keep == keep).all()
        if too_few_left or nothing_changed:
            break
        keep = new_keep
    return A, used

def nearby_weights(centres, lesion_mm, settings):
    """Weight of every landmark: 1 at the lesion, smaller further away (Gaussian of width local_sigma_mm).

    If too few landmarks are near the lesion, all landmarks count the same instead.
    """
    distance_mm = np.linalg.norm(centres - lesion_mm, axis=1)
    weights = np.exp(-distance_mm ** 2 / (2 * settings["local_sigma_mm"] ** 2))

    effective_number = weights.sum() ** 2 / (weights ** 2).sum()
    if effective_number < settings["min_landmarks"]:
        weights = np.ones(len(centres))
    return weights

def estimate_start_point(row, settings):
    """Follow-up start point (numpy voxel index) for one lesion, and the number of landmarks used.
    Many landmarks -> affine, nearby landmarks count more; a few -> shift only; none -> same scanner mm."""
    bl_centres, fu_centres = matched_landmarks(row.pid, row.img_bl, row.img_fu, settings)
    lesion_mm = voxel_to_mm(get_ct_scan_path(row.pid, "BL", row.img_bl), row.bl)
    n = len(bl_centres)

    if n == 0:
        start_mm = lesion_mm
    elif n < settings["min_landmarks"]:
        A, _ = robust_transform(bl_centres, fu_centres, "translation", np.ones(n), settings)
        start_mm = apply_transform(A, lesion_mm)[0]
    else:
        weights = nearby_weights(bl_centres, lesion_mm, settings)
        A, used = robust_transform(bl_centres, fu_centres, "affine", weights, settings)
        start_mm = apply_transform(A, lesion_mm)[0]
        if settings.get("method", "affine") == "affine+tps":
            # only the landmarks the affine kept: a badly segmented organ should not bend the spline
            start_mm = start_mm + tps_correction(A, bl_centres[used], fu_centres[used], lesion_mm,
                                                 settings.get("tps_smoothing", 0.0))

    start_voxel = mm_to_voxel(get_ct_scan_path(row.pid, "FU", row.img_fu), start_mm)
    return start_voxel, n

def needed_scans(*tables):
    """All CT scans (baseline and follow-up) used by the lesions in these tables."""
    scans = set()
    for table in tables:
        for r in table.itertuples():
            scans.add(get_ct_scan_path(r.pid, "BL", r.img_bl))
            scans.add(get_ct_scan_path(r.pid, "FU", r.img_fu))
    return sorted(scans)


def add_start_points(table, settings, desc="start points", column="start"):
    """Add a column (default 'start') with our follow-up start point (numpy voxel index), and the number of landmarks
    used. The first time a scan is used, its landmarks are computed from the mask (~1 s) and saved next to it."""
    start_points, n_landmarks = [], []
    for row in tqdm(table.itertuples(), total=len(table), desc=desc):
        point, n = estimate_start_point(row, settings)
        start_points.append(point)
        n_landmarks.append(n)

    table[column] = pd.Series(start_points, index=table.index, dtype=object)
    table["landmarks"] = n_landmarks