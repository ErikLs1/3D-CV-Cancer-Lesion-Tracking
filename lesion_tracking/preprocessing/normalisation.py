"""
    CT normalisation
"""

import json

import numpy as np

from ..configuration import CropKey

NORMALIZATIONS = ("scan_zscore", "nnunet_ct")

def compute_ct_fingerprint(files, samples_per_lesion=10_000, seed=1234):
    """
        HU statistics of the lessions in the given crop files
    """
    rng = np.random.RandomState(seed)
    samples = []

    for file in files:
        crop = np.load(file)
        bl_lesion = crop[CropKey.BL_CT][crop[CropKey.BL_MASK] > 0]       # HU of the baseline lesion
        fu_lesions = crop[CropKey.FU_CT][crop[CropKey.FU_LAB] > 0]       # HU of the lesions in the follow-up crop
        lesion_hu = np.concatenate([bl_lesion, fu_lesions])
        if len(lesion_hu) > 0:
            samples.append(rng.choice(lesion_hu, samples_per_lesion, replace=True))

    hu = np.concatenate(samples).astype(np.float64)

    return {
        "mean": float(hu.mean()),  # Typical brightness of a lesion
        "std": float(hu.std()),    # How much lesion brightness varies
        "percentile_00_5": float(np.percentile(hu, 0.5)),  # only 0.5% of lesion voxels are darker that this
        "percentile_99_5": float(np.percentile(hu, 99.5))  # only 0.5% of lesion voxels are brighter than this
    }

def load_or_compute_ct_fingerprint(train_files, path):
    """Either load or compute the fingerprint. Idempotent."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
        
    fingerprint = compute_ct_fingerprint(train_files)
    with open(path, "w") as f:
        json.dump(fingerprint, f, indent=2)
    return fingerprint

def normalise(hu, scan_stats, method, fingerprint=None):
    """
        HU crop -> network input.
    """
    hu = hu.astype(np.float32)

    if method == "scan_zscore":
        mean, std = scan_stats
        return (hu - mean) / (std + 1e-6)
    
    if method == "nnunet_ct":
        hu = np.clip(hu, fingerprint["percentile_00_5"], fingerprint["percentile_99_5"])
        return (hu - fingerprint["mean"]) / max(fingerprint["std"], 1e-8)

    raise ValueError(f"unknown normalisation {method!r}, use one of {NORMALIZATIONS}")
