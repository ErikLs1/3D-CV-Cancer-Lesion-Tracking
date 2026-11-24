"""
    Where do the misses happen? Works on saved predictions only (evaluate() rows: pred_x/y/z in the 96^3 window), the
    cached crops (true labels: only for scoring) and the detector maps. No training.

    Miss cases (analyse -> column 'case'):
        hit                                 the point is inside the tracked lesion
        c: in another lesion                the point is inside a different (true) lesion
        far: > 5 mm from the lesion         the head picked a wrong spot (mostly a bad start point)
        a: near, lesion marked              <= 5 mm from the lesion edge and the detector marked the lesion
        b: near, lesion not marked          <= 5 mm, the detector missed the lesion -> needs a better detector
        lesion outside the window           cannot be hit (the start point is too far off)
    Column on_false_alarm: the point sits on detector-marked voxels outside every true lesion.
    Column start_hit: the start point alone (the centre of every window) is already inside the tracked lesion.
    start_summary: how often the head walks off a start that was a hit, and how often it finds a lesion the start missed.
"""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..configuration import CENTRE, INPUT_SIZE, VOXEL_MM, CropKey
from ..training.detector import WINDOW, load_map

THRESHOLD = 0.5         # detector probability that counts as "marked"
NEAR_MM = 5             # a miss this close to the lesion edge is a near miss
START = np.full(3, CENTRE, dtype=np.float32)       # start point in voxels of the 96^3 window (always its centre)


def voxel(point):
    return tuple(np.clip(np.rint(point).astype(int), 0, INPUT_SIZE - 1))


def nearest(mask, point):
    """Nearest True voxel of mask and its distance (voxels); (None, inf) if mask is empty."""
    coords = np.argwhere(mask)
    if not len(coords):
        return None, np.inf
    d = np.linalg.norm(coords - np.asarray(point, dtype=np.float32), axis=1)
    i = int(d.argmin())
    return coords[i], float(d[i])


def analyse(table, preds, maps_dir):
    """
        table: lesions (pid, lesion_id, organ, file) that are in preds; preds: evaluate() rows (lesion, pred_x/y/z,
        registration_mm); maps_dir: detector maps of these crops. One row per lesion with its miss case.
    """
    preds = preds.set_index("lesion")
    rows = []
    for r in tqdm(table.itertuples(), total=len(table), desc="miss cases"):
        name = f"{r.pid}_{r.lesion_id}"
        if name not in preds.index:
            continue
        p = preds.loc[name]
        labels = np.load(r.file)[CropKey.FU_LAB][WINDOW]
        prob = load_map(maps_dir, r.file)[WINDOW]
        tracked = labels == r.lesion_id
        point = np.array([p.pred_x, p.pred_y, p.pred_z], dtype=np.float32)

        v = voxel(point)
        _, dist = nearest(tracked, point)
        marked = bool((prob[tracked] >= THRESHOLD).any()) if tracked.any() else False
        at = int(labels[v])
        if at == r.lesion_id:
            case = "hit"
        elif at > 0:
            case = "c: in another lesion"
        elif not tracked.any():
            case = "lesion outside the window"
        elif dist * VOXEL_MM > NEAR_MM:
            case = "far: > 5 mm from the lesion"
        else:
            case = "a: near, lesion marked" if marked else "b: near, lesion not marked"
        rows.append({
            "lesion": name, "organ": r.organ, "lesion_mm": float((6 * tracked.sum() / np.pi) ** (1 / 3)) * VOXEL_MM,
            "start_mm": float(p.registration_mm), "hit": at == r.lesion_id, "case": case,
            "distance_to_lesion_mm": 0.0 if at == r.lesion_id else dist * VOXEL_MM,
            "lesion_marked": marked, "on_false_alarm": bool(at == 0 and prob[v] >= THRESHOLD),
            "start_hit": int(labels[voxel(START)]) == r.lesion_id,
        })
    return pd.DataFrame(rows)


def groups(rows):
    """The lesion groups every summary is split by."""
    out = {"ALL": rows,
           "lesion < 10 mm": rows[rows.lesion_mm < 10], "lesion >= 10 mm": rows[rows.lesion_mm >= 10],
           "start <= 10 mm": rows[rows.start_mm <= 10], "start > 10 mm": rows[rows.start_mm > 10]}
    for organ, g in rows.groupby("organ"):
        if len(g) >= 10:
            out[organ] = g
    return out


def case_summary(rows):
    """Share of the lesions (%) in each miss case, per group."""
    cases = ["hit", "a: near, lesion marked", "b: near, lesion not marked", "c: in another lesion",
             "far: > 5 mm from the lesion", "lesion outside the window"]
    table = {}
    for name, g in groups(rows).items():
        misses = g[~g.hit]
        table[name] = {"lesions": len(g), **{c: 100 * (g.case == c).mean() for c in cases},
                       "misses": len(misses),
                       "misses on a false alarm %": 100 * misses.on_false_alarm.mean() if len(misses) else np.nan,
                       "near misses: median mm outside": misses.distance_to_lesion_mm[
                           misses.case.str.startswith(("a:", "b:"))].median()}
    return pd.DataFrame(table).T.round(1)


def start_summary(rows):
    """
        Per group: is the start point itself already inside the tracked lesion, and what does the head do with it?
            start hit %                             the start alone would count as a hit
            walked off (start hit, head missed)     the head moved away from a start that was already a hit
            rescued (start missed, head hit)        the head found the lesion from a start that missed it
    """
    table = {}
    for name, g in groups(rows).items():
        off = g[g.start_hit & ~g.hit]
        table[name] = {
            "lesions": len(g), "start hit %": 100 * g.start_hit.mean(), "head hit %": 100 * g.hit.mean(),
            "walked off (start hit, head missed)": len(off),
            "rescued (start missed, head hit)": int((~g.start_hit & g.hit).sum()),
            "walked off -> another lesion (c)": int((off.case == "c: in another lesion").sum()),
            "walked off -> on a false alarm": int(off.on_false_alarm.sum()),
        }
    return pd.DataFrame(table).T.round(1)
