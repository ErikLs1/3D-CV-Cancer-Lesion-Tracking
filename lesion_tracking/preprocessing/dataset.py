"""
    Everything related to dataset, what is used and splitting.
"""


import json

import pandas as pd

from ..configuration import EXCLUDED_PATIENTS, INPUTS_DIR, SPLIT_FILE, CSVCol
from ..helpers import distance_to_scan_edge_mm, get_ct_scan_path, parse_coordinate

def read_split(path=SPLIT_FILE):
    """{patient id: "train", "val" or "test"} from the split file (accepts several spellings of the split names).
    train and val must be in the file; test is optional (patients of a test split are only used by the test cell)."""
    with open(path) as f:
        raw = json.load(f)
    raw = raw[0] if isinstance(raw, list) else raw

    names = {"train": {"train", "training"}, "val": {"val", "valid", "validation"}, "test": {"test", "testing"}}
    split_of = {}
    for split, keys in names.items():
        key = next((k for k in raw if k.lower() in keys), None)
        if key is None and split != "test":
            raise KeyError(f"split file {path} has no '{split}' list (keys: {list(raw)})")
        for pid in raw.get(key, []) if key is not None else []:
            split_of[str(pid)[:10]] = split
    return split_of

def is_usable(r, organs):
    """Only lesions that did not split / merge / appear / disappear, with a clear link, of the wanted organs."""
    if r.get(CSVCol.TOPOLOGY) != "UNCHANGED":
        return False
    if str(r.get(CSVCol.LINKING_UNCLEAR)).lower() == "true":
        return False
    return not organs or r.get(CSVCol.ORGAN) in organs

def collect_lesions(organs=None):
    """
        One row per usable lesion: patient, split, scan ids and the three points (numpy voxel index):
        bl (baseline centre), prop (start point in the follow-up) and fu (true follow-up centre).
    """
    split_of = read_split()
    rows = []
    for csv_path in sorted(INPUTS_DIR.glob("*.csv")):
        pid = csv_path.name[:10]
        if pid not in split_of or pid in EXCLUDED_PATIENTS:
            continue

        for _, r in pd.read_csv(csv_path).iterrows():
            if not is_usable(r, organs):
                continue
            bl = parse_coordinate(r[CSVCol.COG_BL])
            fu = parse_coordinate(r[CSVCol.COG_FU])
            official_reg = parse_coordinate(r[CSVCol.COG_PROPAGATED])
            if bl is None or fu is None or official_reg is None:
                continue

            rows.append({
                "pid": pid,
                "lesion_id": int(r[CSVCol.LESION_ID]),
                "organ": r.get(CSVCol.ORGAN, ""),
                "split": split_of[pid],
                "img_bl": int(float(r.get(CSVCol.IMG_BL, 0))),
                "img_fu": int(float(r[CSVCol.IMG_FU])),
                "bl": bl,
                "fu": fu,
                "official_reg": official_reg,
            })
    return pd.DataFrame(rows)

def take(table, n, seed):
    """A random sample of n lesions (None = all), sorted by patient so each scan is read from disk only once."""
    if n is not None:
        table = table.sample(min(n, len(table)), random_state=seed)
    return table.sort_values(["pid", "lesion_id"]).reset_index(drop=True)

def add_edge_distance(table):
    """Column 'edge_mm': how far the start point is from the follow-up scan border (negative = outside the scan)."""
    table["edge_mm"] = [distance_to_scan_edge_mm(get_ct_scan_path(r.pid, "FU", r.img_fu), r.start)
                        for r in table.itertuples()]