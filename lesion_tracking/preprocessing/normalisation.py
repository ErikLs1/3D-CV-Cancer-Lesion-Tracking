"""
    CT normalisation: every crop is z-scored with the mean and std of its whole scan.
"""

import numpy as np


def normalise(hu, scan_stats):
    """Turn a HU crop into network input: subtract the scan's mean HU and divide by its std."""
    mean, std = scan_stats
    return (hu.astype(np.float32) - mean) / (std + 1e-6)
