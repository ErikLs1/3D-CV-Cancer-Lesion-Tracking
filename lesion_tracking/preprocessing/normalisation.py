"""
    CT normalisation: every crop is z-scored with the mean and std of its whole scan ("scan_zscore").
    Tested and removed: "nnunet_ct" (clip to the training lesions' HU percentiles, z-score with their mean and std),
    no gain (docs/analysis/model_analysis.md).
"""

import numpy as np


def normalise(hu, scan_stats):
    """HU crop -> network input. scan_stats: [mean, std] HU of the whole scan (saved with the crop)."""
    mean, std = scan_stats
    return (hu.astype(np.float32) - mean) / (std + 1e-6)
