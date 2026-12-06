"""
    uniGradICON start point - corrects the landmark point with a pretrained deformable registration network.
    This is the start point the follow-up crops are centred on.

    1. Cut a 192 mm cube around the lesion in the baseline and around the landmark start point in the follow-up.
    2. uniGradICON registers the two cubes (+ a few steps of instance optimisation on this pair).
    3. Move the baseline lesion centre through the deformation.
    
"""

import contextlib
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..helpers import get_ct_scan_path, get_NIfTI_file_header, load_NIfTI_volume, run_on_gpus
from .crops import hu_crop

NET_SIZE = 175          # uniGradICON input: 175^3
WEIGHTS_URL = "https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch"


def load_unigradicon(settings):
    """The pretrained network on the GPU (weights downloaded to settings['weights'] the first time)."""
    from unigradicon import get_unigradicon

    weights = Path(settings["weights"])
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading uniGradICON weights to {weights}")
        urllib.request.urlretrieve(WEIGHTS_URL, weights)
    return get_unigradicon(weights_location=str(weights))


def to_itk(array, step_mm):
    """numpy cube (our axis order) -> itk image, centre at the physical point (0, 0, 0)."""
    import itk

    image = itk.image_from_array(np.ascontiguousarray(array.transpose(2, 1, 0), dtype=np.float32))
    image.SetSpacing([float(step_mm)] * 3)
    image.SetOrigin([float(-(n - 1) / 2 * step_mm) for n in array.shape])
    return image


def unigradicon_points(net, bl_ct, fu_ct, bl_voxels, starts, settings):
    """
        Follow-up points (k, 3) of k lesions of one scan pair from one registration, their shifts from the start points
        (k, 3, mm) and a status. bl_voxels, starts: (k, 3) voxel indices; the cubes are centred on their means.
    """
    from icon_registration.itk_wrapper import register_pair

    bl_centre, fu_centre = bl_voxels.mean(0), starts.mean(0)
    step = settings["roi_mm"] / NET_SIZE
    lo, hi = settings["ct_window"]
    cubes = [(np.clip(hu_crop(path, centre, NET_SIZE, step), lo, hi) - lo) / (hi - lo)       # HU window -> 0..1
             for path, centre in ((bl_ct, bl_centre), (fu_ct, fu_centre))]
    if any(c.max() == c.min() for c in cubes):
        return starts, np.zeros_like(starts), "failed: empty cube"
    bl, fu = (to_itk(c, step) for c in cubes)

    # phi maps baseline (fixed) points to follow-up (moving) points; the optimisation's prints are swallowed
    with contextlib.redirect_stdout(io.StringIO()):
        phi, _ = register_pair(net, fu, bl, finetune_steps=settings["io_iterations"] or None,
                               learning_rate=settings["io_lr"])

    # cube mm = (voxel - cube centre) * voxel size, along the scan's own axes (same as hu_crop)
    bl_spacing, fu_spacing = load_NIfTI_volume(bl_ct)[3], load_NIfTI_volume(fu_ct)[3]
    points = []
    for bl_voxel in bl_voxels:
        moved = phi.TransformPoint([float(x) for x in (bl_voxel - bl_centre) * bl_spacing])
        points.append(fu_centre + np.array([moved[i] for i in range(3)]) / fu_spacing)
    points = np.array(points)
    return points, (points - starts) * fu_spacing, "ok"


def share_groups(rows, share_mm):
    """Lesions of one scan pair, grouped: each is at most share_mm from its group's first lesion (0 = each alone)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["pid"], r["img_bl"], r["img_fu"]), []).append(r)
    out = []
    for (pid, img_bl, _), members in groups.items():
        spacing = get_NIfTI_file_header(get_ct_scan_path(pid, "BL", img_bl))[1]
        while members:
            first = np.asarray(members[0]["bl"], dtype=float)
            near = [r for r in members if np.linalg.norm((np.asarray(r["bl"]) - first) * spacing) <= share_mm]
            out.append(near)
            members = [r for r in members if not any(r is n for n in near)]
    return out


def unigradicon_cache_file(cache_dir, settings):
    """
        One cache file per settings. share_mm (only batching) and the weights path (differs per machine) are not part
        of its name.
    """
    key_settings = {k: v for k, v in settings.items() if k not in ("share_mm", "weights")}
    key = hashlib.sha1(json.dumps(key_settings, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return Path(cache_dir) / f"unigradicon_{key}.json"


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, data):
    """Write to a temporary file first, so a reader (or a crash) never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def run_groups(groups, settings, part_file, gpu=None, save_every=1, progress=False):
    """Register every group on one GPU and save the results in part_file as it goes."""
    import torch

    if gpu is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu)                      # icon_registration uses device "cuda" = the current GPU
    net = load_unigradicon(settings)
    done = read_json(part_file)
    for i, group in enumerate(tqdm(groups, desc="uniGradICON") if progress else groups, 1):
        first = group[0]
        starts = np.array([g["start"] for g in group])
        try:
            points, shifts, status = unigradicon_points(
                net, get_ct_scan_path(first["pid"], "BL", first["img_bl"]),
                get_ct_scan_path(first["pid"], "FU", first["img_fu"]),
                np.array([g["bl"] for g in group]), starts, settings)
        except Exception as error:                      # e.g. CUDA out of memory: keep going, mark it
            points, shifts, status = starts, np.zeros_like(starts), f"failed: {str(error)[:80]}"
        for g, point, shift in zip(group, points, shifts):
            done[g["key"]] = [point.tolist(), shift.tolist(), status, len(group)]
        if i % save_every == 0:
            write_json(part_file, done)
    write_json(part_file, done)
    return len(groups)


def split_by_patient(groups, n):
    """n lists of groups of about the same size; one patient's groups stay together (scans read once)."""
    by_patient = {}
    for g in groups:
        by_patient.setdefault(g[0]["pid"], []).append(g)
    shards = [[] for _ in range(n)]
    for patient_groups in sorted(by_patient.values(), key=len, reverse=True):
        min(shards, key=len).extend(patient_groups)
    return [s for s in shards if s]


def add_unigradicon_starts(table, cache_dir, settings):
    """
        Add the columns 'start_ugi', 'start_ugi_shift_mm', 'start_ugi_status' and 'start_ugi_group' (lesions sharing
        the registration). Needs the landmark point in 'start'. Uses all visible GPUs; results are saved while running,
        so a stopped run continues where it stopped.
    """
    import torch

    cache_file = unigradicon_cache_file(cache_dir, settings)
    parts = lambda: sorted(cache_file.parent.glob(cache_file.stem + ".part*.json"))

    def merge():
        cached = read_json(cache_file)
        for part in parts():
            cached.update(read_json(part))
        write_json(cache_file, cached)
        for part in parts():
            part.unlink()
        return cached

    cached = merge()                                    # results of an earlier (interrupted) run
    todo = [r for r in table.itertuples() if f"{r.pid}_{r.lesion_id}" not in cached]
    gpus = max(torch.cuda.device_count(), 1)
    print(f"uniGradICON: {len(table) - len(todo)} lesions cached, {len(todo)} to compute ({cache_file.name})")

    if todo:
        lesions = [{"key": f"{r.pid}_{r.lesion_id}", "pid": r.pid, "img_bl": int(r.img_bl), "img_fu": int(r.img_fu),
                    "bl": np.asarray(r.bl, dtype=float).tolist(),
                    "start": np.asarray(r.start, dtype=float).tolist()} for r in todo]
        groups = share_groups(sorted(lesions, key=lambda g: g["pid"]), settings.get("share_mm", 0))
        shards = split_by_patient(groups, gpus)
        print(f"  {len(groups)} registrations for {len(todo)} lesions on {len(shards)} GPU(s)")
        part = lambda i: cache_file.with_name(f"{cache_file.stem}.part{i}.json")
        if len(shards) == 1:
            run_groups(shards[0], settings, part(0), gpu=0, progress=True)
        else:                                           # one process per GPU, progress counted from the part files
            run_on_gpus([(run_groups, {"groups": shard, "settings": settings, "part_file": part(i)})
                         for i, shard in enumerate(shards)], len(shards), total=len(todo),
                        progress=lambda: sum(len(read_json(part(i))) for i in range(len(shards))),
                        desc="uniGradICON", poll_s=20)
        cached = merge()

    entries = [cached[f"{r.pid}_{r.lesion_id}"] for r in table.itertuples()]
    table["start_ugi"] = pd.Series([np.array(e[0]) for e in entries], index=table.index, dtype=object)
    table["start_ugi_shift_mm"] = [float(np.linalg.norm(e[1])) for e in entries]
    table["start_ugi_status"] = [e[2] for e in entries]
    table["start_ugi_group"] = [e[3] if len(e) > 3 else 1 for e in entries]


def use_unigradicon_start(table, start_dir, settings):
    """
        Make the uniGradICON point the start point ('start'); the landmark point moves to 'start_landmarks' and is kept
        where uniGradICON failed (4 of 2417 lesions). Returns how many lesions kept it.
    """
    add_unigradicon_starts(table, start_dir, settings)
    ok = (table.start_ugi_status == "ok").values
    table["start_landmarks"] = table.start
    table["start"] = pd.Series([u if good else s for u, s, good in zip(table.start_ugi, table.start, ok)],
                               index=table.index, dtype=object)
    table["start_method"] = [m + " -> unigradicon" if good else m + " (unigradicon failed)"
                             for m, good in zip(table.start_method, ok)]
    return int((~ok).sum())
