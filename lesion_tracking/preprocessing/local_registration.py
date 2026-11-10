"""
    Local image registration: refine a start point by aligning the CT around the lesion.

    The organ-shift start point only knows where the organ's centre went. Here we cut a box around the baseline lesion
    and a larger box around the start point in the follow-up, and let SimpleITK find the rigid (or affine) motion that
    best lines up the tissue in them. The lesion itself is masked out: it grows or shrinks between the scans and would
    pull the alignment. If the lesion sits in an organ (liver, lung, ...), only that organ and a margin around it are
    used, because neighbouring structures (ribs, spine) move differently.

    The motion is centred on the lesion, so the lesion centre moves by exactly the found translation.
    A result is only accepted if it improves the image match and stays within max_correction_mm.
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from ..helpers import get_ct_scan_path, get_segmented_images_path, load_NIfTI_volume, mm_to_voxel, voxel_to_mm

def box(path, centre, step_mm, size, order, fill):
    """A cube of size^3 samples, step_mm apart, centred on a voxel index of the scan at `path` (axes = scan axes)."""
    raw, slope, inter, spacing = load_NIfTI_volume(path)
    offsets = (np.arange(size) - (size - 1) / 2) * step_mm
    grid = np.meshgrid(*[centre[a] + offsets / spacing[a] for a in range(3)], indexing="ij")
    values = ndimage.map_coordinates(raw, grid, order=order, mode="constant", cval=fill, output=np.float32)
    return values, slope, inter

def hu_box(path, centre, step_mm, size, hu_range):
    """CT box in HU, clipped to hu_range (outside the scan = air)."""
    _, slope, inter, _ = load_NIfTI_volume(path)
    values, _, _ = box(path, centre, step_mm, size, order=1, fill=(-1024 - inter) / slope)
    return np.clip(values * slope + inter, *hu_range)

def label_box(path, centre, step_mm, size):
    """Label box (nearest neighbour, outside the scan = 0)."""
    return box(path, centre, step_mm, size, order=0, fill=0)[0].astype(np.int16)

def to_image(array, step_mm, dtype=sitk.sitkFloat32):
    """numpy cube -> SimpleITK image whose physical point (0, 0, 0) is the cube centre, axes in our order."""
    image = sitk.Cast(sitk.GetImageFromArray(np.ascontiguousarray(array.transpose(2, 1, 0))), dtype)
    image.SetSpacing([step_mm] * 3)
    image.SetOrigin([-(array.shape[0] - 1) / 2 * step_mm] * 3)
    return image

def fixed_mask(bl_lesions, bl_organs, host, step_mm, settings):
    """
        Which baseline voxels the match is measured on: away from every lesion and, if the lesion sits in an organ,
        inside that organ (plus a margin, so its edge - the most useful part - is included).
    """
    lesion_margin = max(1, int(round(settings["lesion_margin_mm"] / step_mm)))
    mask = ~ndimage.binary_dilation(bl_lesions > 0, iterations=lesion_margin)
    if host is not None:
        organ_margin = max(1, int(round(settings["organ_margin_mm"] / step_mm)))
        organ = ndimage.binary_dilation(bl_organs == host, iterations=organ_margin)
        if (mask & organ).sum() >= settings["min_mask_voxels"]:
            mask &= organ
    return mask

def metric_value(fixed, moving, mask, transform):
    """Image mismatch (Mattes mutual information, lower = better) for one transform, without optimising."""
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricFixedMask(mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(transform)
    return reg.MetricEvaluate(fixed, moving)

def register(fixed, moving, mask, settings):
    """Find the transform (baseline box mm -> follow-up box mm) that best matches the two boxes."""
    transform = sitk.AffineTransform(3) if settings["transform"] == "affine" else sitk.Euler3DTransform()
    transform.SetCenter((0.0, 0.0, 0.0))                     # rotate / scale around the lesion

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(settings["sampling"], seed=0)
    reg.SetMetricFixedMask(mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.05, numberOfIterations=200,
                                                 relaxationFactor=0.7)
    reg.SetOptimizerScalesFromPhysicalShift()
    # coarse to fine: first blurred and at half resolution (large motions), then sharp
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(transform, inPlace=False)
    return reg.Execute(fixed, moving)

def refine_point(bl_ct, fu_ct, bl_lesions, bl_organs, bl_voxel, start_voxel, host, settings):
    """
        Paths of the baseline CT, follow-up CT, baseline lesion labels and baseline TotalSegmentator labels, the
        baseline lesion centre and the follow-up start point (voxel indices), and the host organ label (or None).
        Returns (refined start point as a follow-up voxel index, status). status is "local" if the result was
        used, otherwise why it was rejected (the old start point is returned then).
    """
    step = settings["step_mm"]
    n_fixed = int(round(settings["fixed_mm"] / step))
    n_moving = int(round(settings["moving_mm"] / step))

    fixed_np = hu_box(bl_ct, bl_voxel, step, n_fixed, settings["hu_range"])
    moving_np = hu_box(fu_ct, start_voxel, step, n_moving, settings["hu_range"])
    lesions = label_box(bl_lesions, bl_voxel, step, n_fixed)
    organs_centre = mm_to_voxel(bl_organs, voxel_to_mm(bl_ct, bl_voxel))   # the TS mask may use its own grid
    organs = label_box(bl_organs, organs_centre, step, n_fixed)
    mask_np = fixed_mask(lesions, organs, host, step, settings)
    if mask_np.sum() < settings["min_mask_voxels"]:
        return start_voxel, "rejected: too little tissue"

    fixed, moving = to_image(fixed_np, step), to_image(moving_np, step)
    mask = to_image(mask_np.astype(np.uint8), step, sitk.sitkUInt8)
    try:
        transform = register(fixed, moving, mask, settings)
        before = metric_value(fixed, moving, mask, sitk.TranslationTransform(3))
        after = metric_value(fixed, moving, mask, transform)
    except RuntimeError:                                     # e.g. too few samples inside the moving box
        return start_voxel, "rejected: registration failed"

    shift_mm = np.array(transform.TransformPoint((0.0, 0.0, 0.0)))   # where the lesion centre went
    if np.linalg.norm(shift_mm) > settings["max_correction_mm"]:
        return start_voxel, "rejected: too far"
    if after >= before:
        return start_voxel, "rejected: no better match"
    spacing = load_NIfTI_volume(fu_ct)[3]
    return start_voxel + shift_mm / spacing, "local"

def refine_start(row, start_voxel, host, settings):
    """refine_point for one row of the lesion table."""
    return refine_point(
        get_ct_scan_path(row.pid, "BL", row.img_bl),
        get_ct_scan_path(row.pid, "FU", row.img_fu),
        get_ct_scan_path(row.pid, "BL", row.img_bl, "mask"),
        get_segmented_images_path(row.pid, "BL", row.img_bl),
        np.asarray(row.bl, dtype=float), np.asarray(start_voxel, dtype=float), host, settings,
    )
