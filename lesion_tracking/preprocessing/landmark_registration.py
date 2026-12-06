"""
    Landmark registration: a rough first guess of where the baseline lesion is in the follow-up scan.

    1. The organs found in both scans are the landmarks; their centres are compared.
    2. Fit a transform that moves the baseline centres onto the follow-up centres.
    3. Move the baseline lesion centre with this transform. The result is the landmark start point: uniGradICON
       (registration.py) starts from it, and it is the fallback where uniGradICON fails.

    Organ-specific start point (settings["start_method"] == "host_organ"):
    if the lesion sits inside a trusted organ (settings["host_organs"]) that is found in both scans, we skip steps 2-3
    and move the lesion by exactly as much as that organ's centre moved. All other lesions use steps 1-3.
"""

import json

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..helpers import get_ct_scan_path, get_segmented_images_path, mm_to_voxel, voxel_to_mm
from .segmentation import host_organ, landmarks


def matched_landmarks(pid, img_bl, img_fu, settings):
    """
        Organs found in both scans: their numbers and their centres in the baseline and in the follow-up
        (scanner mm, same order).
    """
    bl = landmarks(get_segmented_images_path(pid, "BL", img_bl), settings["min_volume_ml"], settings["edge_voxels"])
    fu = landmarks(get_segmented_images_path(pid, "FU", img_fu), settings["min_volume_ml"], settings["edge_voxels"])

    organs, bl_centres, fu_centres = [], [], []
    for organ, (bl_centre, bl_volume) in bl.items():
        if organ not in fu:
            continue
        fu_centre, fu_volume = fu[organ]
        volume_change = abs(fu_volume / bl_volume - 1)
        if volume_change <= settings["max_volume_change"]:
            organs.append(organ)
            bl_centres.append(bl_centre)
            fu_centres.append(fu_centre)

    return organs, np.array(bl_centres).reshape(-1, 3), np.array(fu_centres).reshape(-1, 3)


def fit_transform(src, dst, kind, weights):
    """
        Fit a transform that moves the baseline centres onto the follow-up centres (weighted least squares).
        kind='translation' fits only a shift, 'affine' also rotation and scaling. Returns a (4, 3) matrix.
    """
    if kind == "translation":
        shift = np.average(dst - src, axis=0, weights=weights)
        return np.vstack([np.eye(3), shift])

    src_1 = np.hstack([src, np.ones((len(src), 1))])
    w = np.sqrt(weights)[:, None]
    return np.linalg.lstsq(src_1 * w, dst * w, rcond=None)[0]


def apply_transform(A, points):
    """Move points (N, 3) with the transform."""
    points = np.atleast_2d(points)
    points_1 = np.hstack([points, np.ones((len(points), 1))])
    return points_1 @ A


def robust_transform(src, dst, kind, weights, settings):
    """
        Fit the transform, drop the landmarks that disagree with the rest (a moved organ, a bad
        segmentation) and fit again.
    """
    keep = np.ones(len(src), dtype=bool)
    for _ in range(3):
        A = fit_transform(src[keep], dst[keep], kind, weights[keep])

        miss_mm = np.linalg.norm(apply_transform(A, src) - dst, axis=1)
        limit_mm = max(settings["outlier_mm"], 3 * np.median(miss_mm[keep]))
        new_keep = miss_mm <= limit_mm

        too_few_left = new_keep.sum() < settings["min_landmarks"]
        nothing_changed = (new_keep == keep).all()
        if too_few_left or nothing_changed:
            break
        keep = new_keep
    return A


def nearby_weights(centres, lesion_mm, settings):
    """
        Weight of every landmark: 1 at the lesion, smaller further away.
        If too few landmarks are near the lesion, all of them count the same.
    """
    distance_mm = np.linalg.norm(centres - lesion_mm, axis=1)
    weights = np.exp(-distance_mm ** 2 / (2 * settings["local_sigma_mm"] ** 2))

    effective_number = weights.sum() ** 2 / (weights ** 2).sum()
    if effective_number < settings["min_landmarks"]:
        weights = np.ones(len(centres))
    return weights


def estimate_start_point(row, settings):
    """
        The landmark start point of one lesion (follow-up voxel index). Also returns the number of
        landmarks, the host organ (or None) and the method used:
            "host_organ"  - moved together with its own organ
            "affine"      - many landmarks: affine fit, nearby landmarks count more
            "translation" - a few landmarks: shift only
            "none"        - no landmarks: same scanner mm as in the baseline
    """
    organs, bl_centres, fu_centres = matched_landmarks(row.pid, row.img_bl, row.img_fu, settings)
    lesion_mm = voxel_to_mm(get_ct_scan_path(row.pid, "BL", row.img_bl), row.bl)
    n = len(organs)

    host = host_organ(get_segmented_images_path(row.pid, "BL", row.img_bl), lesion_mm, settings["host_radius_mm"])

    use_host = (settings["start_method"] == "host_organ" and host in settings["host_organs"] and host in organs)

    if use_host:
        i = organs.index(host)
        start_mm = lesion_mm + (fu_centres[i] - bl_centres[i])
        method = "host_organ"
    elif n == 0:
        start_mm = lesion_mm
        method = "none"
    elif n < settings["min_landmarks"]:
        A = robust_transform(bl_centres, fu_centres, "translation", np.ones(n), settings)
        start_mm = apply_transform(A, lesion_mm)[0]
        method = "translation"
    else:
        start_mm = affine_start(bl_centres, fu_centres, lesion_mm, settings)
        method = "affine"

    return mm_to_voxel(get_ct_scan_path(row.pid, "FU", row.img_fu), start_mm), n, host, method


def affine_start(bl_centres, fu_centres, lesion_mm, settings):
    """Lesion position (scanner mm) from an affine fit of all landmarks, nearby ones counting more."""
    weights = nearby_weights(bl_centres, lesion_mm, settings)
    A = robust_transform(bl_centres, fu_centres, "affine", weights, settings)
    return apply_transform(A, lesion_mm)[0]


def needed_scans(*tables):
    """All CT scans (baseline and follow-up) used by the lesions in these tables."""
    scans = set()
    for table in tables:
        for r in table.itertuples():
            scans.add(get_ct_scan_path(r.pid, "BL", r.img_bl))
            scans.add(get_ct_scan_path(r.pid, "FU", r.img_fu))
    return sorted(scans)


def cached_entry(entry):
    """
        Read one entry of start_points.json: start point, number of landmarks, host organ and method.
        Older entries keep the start point in details["pre_start"].
    """
    start, n, host, method, *rest = entry
    details = rest[0] if rest else None
    if details:
        start = details["pre_start"]
        method = method.split("+")[0].split(" (")[0]
    return np.array(start), n, host, method


def add_start_points(table, settings, cache_file):
    """
        Add the landmark start point of every lesion ('start') and the columns 'landmarks', 'host_organ'
        and 'start_method'. Results are saved in cache_file, so each lesion is computed only once.
    """
    cached = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    results = {}
    for row in tqdm(table.sort_values("pid").itertuples(), total=len(table), desc="start points"):
        key = f"{row.pid}_{row.lesion_id}"
        if key in cached:
            results[row.Index] = cached_entry(cached[key])
        else:
            start, n, host, method = estimate_start_point(row, settings)
            results[row.Index] = (start, n, host, method)
            cached[key] = [np.asarray(start).tolist(), n, host, method]

    cache_file.write_text(json.dumps(cached))
    point, n, host, method = (pd.Series([results[i][k] for i in table.index], index=table.index, dtype=object)
                              for k in range(4))

    table["start"] = point
    table["landmarks"] = n.astype(int)
    table["host_organ"] = host
    table["start_method"] = method.astype(str)
