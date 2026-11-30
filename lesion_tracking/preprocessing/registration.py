"""
    uniGradICON start point (settings in configuration.UNIGRADICON): the point the follow-up crops are centred on.

    uniGradICON (https://github.com/uncbiag/uniGradICON) is a pretrained deformable registration network. It can follow
    non-rigid motion (breathing lungs, liver), and it is not the dataset's official registration, so it may be used as
    a start point.

    Pipeline, per lesion:
        1. Cut two cubes of roi_mm (175^3 voxels = the network's input size, so nothing is resized):
             baseline cube  - centred on the baseline lesion centre
             follow-up cube - centred on the landmark start point (landmark_registration.py)
           Both cubes use the scans' own voxel axes and their centre is the physical point (0, 0, 0).
        2. uniGradICON registers them (+ io_iterations steps of instance optimisation on this pair).
        3. The transform maps baseline cube points to follow-up cube points: the lesion centre is pushed through it.
    Speed: lesions of one scan pair within share_mm of each other share one pair of cubes (centred on their mean), so
    one registration serves them all; io_iterations (instance optimisation) costs most of the time.
    Install on the HPC: pip install unigradicon  (check that it does not replace your torch version)
"""

import contextlib
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from scipy import ndimage

from ..helpers import get_ct_scan_path, get_NIfTI_file_header, load_NIfTI_volume

NET_SIZE = 175          # uniGradICON input: 175^3
WEIGHTS_URL = "https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch"


def hu_box(path, centre, step_mm, size, hu_range):
    """A cube of size^3 CT values in HU, step_mm apart, centred on `centre` (a voxel index of the scan at `path`),
    along the scan's own voxel axes, clipped to hu_range. Outside the scan is air."""
    raw, slope, inter, spacing = load_NIfTI_volume(path)
    offsets = (np.arange(size) - (size - 1) / 2) * step_mm
    grid = np.meshgrid(*[centre[a] + offsets / spacing[a] for a in range(3)], indexing="ij")
    values = ndimage.map_coordinates(raw, grid, order=1, mode="constant", cval=(-1024 - inter) / slope,
                                     output=np.float32)
    return np.clip(values * slope + inter, *hu_range)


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
    """Follow-up voxel indices of several lesions of one scan pair, from ONE registration.
    bl_voxels: (k, 3) baseline lesion centres, starts: (k, 3) their follow-up start points (voxel indices).
    The cubes are centred on the mean of each; the transform is a full deformation field, so every lesion is read
    out at its own position. Returns points (k, 3), shifts from the start points (k, 3, mm) and a status."""
    from icon_registration.itk_wrapper import register_pair

    bl_centre, fu_centre = bl_voxels.mean(0), starts.mean(0)
    step = settings["roi_mm"] / NET_SIZE
    lo, hi = settings["ct_window"]
    cubes = [(hu_box(path, centre, step, NET_SIZE, (lo, hi)) - lo) / (hi - lo)       # HU window -> 0..1
             for path, centre in ((bl_ct, bl_centre), (fu_ct, fu_centre))]
    if any(c.max() == c.min() for c in cubes):
        return starts, np.zeros_like(starts), "failed: empty cube"
    bl, fu = (to_itk(c, step) for c in cubes)

    # register_pair(net, moving, fixed): phi maps fixed (baseline) points to moving (follow-up) points.
    # The instance optimisation prints its loss every step, so the output is swallowed.
    with contextlib.redirect_stdout(io.StringIO()):
        phi, _ = register_pair(net, fu, bl, finetune_steps=settings["io_iterations"] or None,
                               learning_rate=settings["io_lr"])

    # cube mm = (voxel - cube centre) * voxel size, along the scan's own axes (same as hu_box)
    bl_spacing, fu_spacing = load_NIfTI_volume(bl_ct)[3], load_NIfTI_volume(fu_ct)[3]
    points = []
    for bl_voxel in bl_voxels:
        moved = phi.TransformPoint([float(x) for x in (bl_voxel - bl_centre) * bl_spacing])
        points.append(fu_centre + np.array([moved[i] for i in range(3)]) / fu_spacing)
    points = np.array(points)
    return points, (points - starts) * fu_spacing, "ok"


def share_groups(rows, share_mm):
    """Lesions (dicts) of one scan pair, grouped so that every lesion is at most share_mm from its group's first lesion
    (baseline). Each group is registered once. share_mm 0 = every lesion alone."""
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
    """One cache per settings, inside the crop folder (the follow-up cube is centred on that folder's start points).
    share_mm is left out of the key: it only changes how lesions are batched, so results with and without sharing
    go in the same cache (an earlier run without sharing is continued, not restarted). The weights path is left out
    too: it contains the project folder, so the same results would get another name on another machine."""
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
    """Register every group (list of lesion dicts) on one GPU and save the results in part_file as it goes.
    Runs in its own process when several GPUs are used (gpu = its index)."""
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
    """n lists of groups with about the same number of registrations; one patient's groups stay together, so each
    process reads a patient's scans only once."""
    by_patient = {}
    for g in groups:
        by_patient.setdefault(g[0]["pid"], []).append(g)
    shards = [[] for _ in range(n)]
    for patient_groups in sorted(by_patient.values(), key=len, reverse=True):
        min(shards, key=len).extend(patient_groups)
    return [s for s in shards if s]


def add_unigradicon_starts(table, cache_dir, settings, column="start_ugi", gpus=None, start_column=None):
    """Add columns '<column>' (follow-up voxel index), '<column>_shift_mm', '<column>_status' and '<column>_group'
    (how many lesions shared the registration). Needs the 'start' column from add_start_points (the landmark point).
    The follow-up cube is centred on the landmark point, or on start_column if given
    (e.g. a second pass from the first pass result; use settings with their own key, like UNIGRADICON_PASS2).
    Nearby lesions of one scan pair share one registration (settings['share_mm']).
    gpus: how many GPUs to use (None = all visible). With more than one, each GPU gets its own process and its own
    share of the patients. Results are saved while running (unigradicon_<key>.json, plus .part<i>.json files while
    a run is going), so running the cell again continues where it stopped, also with a different number of GPUs.
    Returns the seconds per newly computed lesion."""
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
    gpus = gpus or max(torch.cuda.device_count(), 1)
    print(f"uniGradICON: {len(table) - len(todo)} lesions cached, {len(todo)} to compute ({cache_file.name})")

    begin = time.time()
    if todo:
        lesions = [{"key": f"{r.pid}_{r.lesion_id}", "pid": r.pid, "img_bl": int(r.img_bl), "img_fu": int(r.img_fu),
                    "bl": np.asarray(r.bl, dtype=float).tolist(),
                    "start": np.asarray(getattr(r, start_column or "start"), dtype=float).tolist()} for r in todo]
        groups = share_groups(sorted(lesions, key=lambda g: g["pid"]), settings.get("share_mm", 0))
        shards = split_by_patient(groups, gpus)
        print(f"  {len(groups)} registrations for {len(todo)} lesions on {len(shards)} GPU(s)")
        part = lambda i: cache_file.with_name(f"{cache_file.stem}.part{i}.json")
        if len(shards) == 1:
            run_groups(shards[0], settings, part(0), gpu=0, progress=True)
        else:
            run_parallel(shards, settings, part)
        cached = merge()

    entries = [cached[f"{r.pid}_{r.lesion_id}"] for r in table.itertuples()]
    table[column] = pd.Series([np.array(e[0]) for e in entries], index=table.index, dtype=object)
    table[f"{column}_shift_mm"] = [float(np.linalg.norm(e[1])) for e in entries]
    table[f"{column}_status"] = [e[2] for e in entries]
    table[f"{column}_group"] = [e[3] if len(e) > 3 else 1 for e in entries]
    return (time.time() - begin) / len(todo) if todo else None


def use_unigradicon_start(table, start_dir, settings, gpus=None):
    """Make the uniGradICON point the start point ('start'), the crops are then cut around it.
    The landmark point is kept in 'start_landmarks' (for comparison) and is used where uniGradICON failed (4 of 2417
    lesions). start_dir: the landmark start point folder (crop_cache_dir(START_SETTINGS)), where the uniGradICON
    results are saved; lesions not in them yet are registered first (needs a GPU, see add_unigradicon_starts).
    Returns the number of lesions that kept the landmark point."""
    add_unigradicon_starts(table, start_dir, settings, gpus=gpus)
    ok = (table.start_ugi_status == "ok").values
    table["start_landmarks"] = table.start
    table["start"] = pd.Series([u if good else s for u, s, good in zip(table.start_ugi, table.start, ok)],
                               index=table.index, dtype=object)
    table["start_method"] = [m + " -> unigradicon" if good else m + " (unigradicon failed)"
                             for m, good in zip(table.start_method, ok)]
    return int((~ok).sum())


def run_parallel(shards, settings, part):
    """One process per GPU. The notebook shows one progress bar, counted from the part files every 20 s."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait

    total = sum(len(g) for shard in shards for g in shard)
    ctx = mp.get_context("spawn")                       # CUDA cannot be used in forked processes
    pool = ProcessPoolExecutor(len(shards), mp_context=ctx)
    try:
        with tqdm(total=total, desc="uniGradICON") as bar:
            running = [pool.submit(run_groups, shard, settings, part(i), i) for i, shard in enumerate(shards)]
            while True:
                finished, _ = wait(running, timeout=20)
                bar.update(sum(len(read_json(part(i))) for i in range(len(shards))) - bar.n)
                if len(finished) == len(running):
                    break
            for future in running:
                future.result()                         # raise a worker's error here
    except BaseException:                               # stopped in the notebook or a worker failed: stop all GPUs
        for process in list(pool._processes.values()):
            process.terminate()
        raise                                           # what was saved stays in the part files for the next run
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
