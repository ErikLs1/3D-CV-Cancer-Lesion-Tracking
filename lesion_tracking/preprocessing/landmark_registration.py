"""
    Landmark registration tells us where is the baseline lesion is roughly located in the follow-up scan

    1. Take the organs found in both scans and their centeres are the landmarks.
    2. Fir a transform that moves the baseline centres onto the follow-up centres.
    3. Move the baseline lesion center with transform. The result is the start point for fu or the center of the fu crop the model searches in.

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
    """Structures found in both scans: their organ numbers (list of N) and their centres (scanner mm),
    baseline (N, 3) and follow-up (N, 3). Row i of both arrays belongs to organs[i]."""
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

def estimate_start_point(row, settings, details=None):
    """Follow-up start point (numpy voxel index) for one lesion.
    Also returns the number of landmarks, the organ the lesion sits in (None if none) and which method was used:
        "host_organ"  - moved together with its own organ (only in host_organ mode)
        "affine"      - many landmarks: affine transform, nearby landmarks count more
        "translation" - a few landmarks: shift only
        "none"        - no landmarks: same scanner mm as in the baseline
    With local registration "+local" is added (or why it was rejected).
    details: optional dict. If local registration runs, it gets the point before refinement ("pre_start"), what the
    registration found (match before/after, shift in mm, voxel spacing) and its status."""
    organs, bl_centres, fu_centres = matched_landmarks(row.pid, row.img_bl, row.img_fu, settings)
    lesion_mm = voxel_to_mm(get_ct_scan_path(row.pid, "BL", row.img_bl), row.bl)
    n = len(organs)

    # Which organ is the lesion in? Looked up in every mode, so results can always be split by it
    host = host_organ(get_segmented_images_path(row.pid, "BL", row.img_bl), lesion_mm, settings["host_radius_mm"])

    # The organ must be on the trusted list and found in both scans. Being in `organs` means it also passed the
    # size, scan border and volume change checks, so a cut-off or very changed organ is never used.
    use_host = (settings["start_method"] == "host_organ" and host in settings["host_organs"] and host in organs)

    if use_host:
        # The organ's centre moved by (follow-up centre - baseline centre); the lesion inside it moves the same way
        i = organs.index(host)
        start_mm = lesion_mm + (fu_centres[i] - bl_centres[i])
        method = "host_organ"
    elif n == 0:
        start_mm = lesion_mm
        method = "none"
    elif n < settings["min_landmarks"]:
        A, _ = robust_transform(bl_centres, fu_centres, "translation", np.ones(n), settings)
        start_mm = apply_transform(A, lesion_mm)[0]
        method = "translation"
    else:
        start_mm = affine_start(bl_centres, fu_centres, lesion_mm, settings)
        method = "affine"

    fu_ct = get_ct_scan_path(row.pid, "FU", row.img_fu)
    local = settings.get("local")
    if not (local and (not local["only_host_organ"] or use_host) and host not in local.get("skip_organs", [])):
        return mm_to_voxel(fu_ct, start_mm), n, host, method

    # Refine the point by aligning the CT around the lesion (see local_registration.py)
    from .local_registration import refine_start        # imported here: SimpleITK is only needed when used
    pre = mm_to_voxel(fu_ct, start_mm)
    found = {"pre_start": np.asarray(pre, dtype=float).tolist()}
    start_voxel, status = refine_start(row, pre, host, local, found)
    found["status"] = status
    if details is not None:
        details.update(found)
    method += "+local" if status == "local" else f" ({status})"
    return start_voxel, n, host, method

def affine_start(bl_centres, fu_centres, lesion_mm, settings):
    """Whole-body landmark fit (nearby landmarks count more) applied to the lesion, scanner mm."""
    weights = nearby_weights(bl_centres, lesion_mm, settings)
    A, _ = robust_transform(bl_centres, fu_centres, "affine", weights, settings)
    return apply_transform(A, lesion_mm)[0]

def pre_local_start(details, start):
    """Start point before local registration, from the saved details (also from multi-start caches, main-5).
    Falls back to `start` if local registration did not run."""
    if not details:
        return np.asarray(start, dtype=float)
    if "candidates" in details:
        details = details["candidates"][0]
    return np.asarray(details.get("pre_start", start), dtype=float)

def needed_scans(*tables):
    """All CT scans (baseline and follow-up) used by the lesions in these tables."""
    scans = set()
    for table in tables:
        for r in table.itertuples():
            scans.add(get_ct_scan_path(r.pid, "BL", r.img_bl))
            scans.add(get_ct_scan_path(r.pid, "FU", r.img_fu))
    return sorted(scans)


def add_start_points(table, settings, desc="start points", column="start", cache_file=None):
    """Add a column (default 'start') with our follow-up start point (numpy voxel index), and the columns
        'landmarks'          - number of landmarks found in both scans
        'host_organ'         - TotalSegmentator label of the organ the lesion sits in (None if none)
        '<column>_method'    - how the start point was made, e.g. 'start_method' (see estimate_start_point)
        '<column>_local'     - local registration details (point before refinement, match before/after, shift),
                               None if it did not run; lets other acceptance rules be tried without re-running
    The first time a scan is used, its landmarks are computed from the mask (~1 s) and saved next to it.

    cache_file: optional JSON file. Lesions already in it are read from it, new ones are computed and added.
    Use the crop cache folder's file: the crops are cut around these points, so they must stay the same between
    runs (local registration gives a slightly different point every time it is run)."""
    cached = json.loads(cache_file.read_text()) if cache_file is not None and cache_file.exists() else {}

    # one patient after the other, so each patient's scans are read from disk only once (load_NIfTI_volume cache)
    results = {}
    for row in tqdm(table.sort_values("pid").itertuples(), total=len(table), desc=desc):
        key = f"{row.pid}_{row.lesion_id}"
        if key in cached:
            start, n, host, method, *rest = cached[key]          # older caches have no details (4 entries)
            results[row.Index] = (np.array(start), n, host, method, rest[0] if rest else None)
        else:
            details = {}
            start, n, host, method = estimate_start_point(row, settings, details)
            results[row.Index] = (start, n, host, method, details or None)
            cached[key] = [np.asarray(start).tolist(), n, host, method, details or None]

    if cache_file is not None:
        cache_file.write_text(json.dumps(cached))
    point, n, host, method, details = (pd.Series([results[i][k] for i in table.index], index=table.index,
                                                 dtype=object) for k in range(5))

    table[column] = point
    table["landmarks"] = n.astype(int)
    table["host_organ"] = host
    table[f"{column}_method"] = method.astype(str)
    table[f"{column}_local"] = details      # local registration details (dict) or None