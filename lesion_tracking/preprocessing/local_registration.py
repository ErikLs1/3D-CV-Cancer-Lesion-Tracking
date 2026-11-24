"""
    Local image registration - makes the follow-up start position of a lesion more precise.

    Landmark registration gives us a approximate point of where the lesion is in the follow-up scan. It only knows
    how far organ CENTRES moved, not how the tissue right around the lesion moved. This step fixes that by lining
    up the CT around the lesion between the two scans.
    
    Pipeline:
        1. Cut two boxes, with one sample every step_mm:
             fixed box  - baseline CT, fixed_mm wide, centred on the baseline lesion centre
             moving box - follow-up CT, moving_mm wide (larger, so there is room to search), centred on the start point
        2. Choose which baseline voxels the match is measured on (fixed_mask):
             - not the lesions (+ lesion_margin_mm): they grow or shrink between the scans and would pull the match
             - if the lesion sits in an organ: only that organ (+ organ_margin_mm), because neighbouring structures
               (ribs, spine) move differently from the organ
        3. SimpleITK tries many rigid motions of the fixed box inside the moving box and keeps the one where the tissue
           matches best.
        4. Both boxes are centred on the lesion, and the lesion is the point (0, 0, 0). So where (0, 0, 0) ends up after
           the motion is exactly how far the lesion centre moved, in mm.
        5. The result is only used if it matches better than not moving at all, and if the correction is at most
           max_correction_mm. Otherwise the old start point is kept, and the status says why.
    Lung lesions (host in lung_organs) are compared in lung_hu_range instead of hu_range, so vessels and airways
    count.
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from ..helpers import get_ct_scan_path, get_segmented_images_path, load_NIfTI_volume, mm_to_voxel, voxel_to_mm

AIR_HU = -1024 # Values not taken into consideration
HISTOGRAM_BINS = 32 

# 1. Cut boxes out of a scan
def sample_box(path, centre, step_mm, size, order, fill):
    """
        A cube of size^3 values, step_mm apart, centred on `centre` (a voxel index of the scan at `path`).
        The cube axes are the scan's own voxel axes.
        order: 1 = linear interpolation (for CT), 0 = nearest voxel (for labels, so no label gets mixed).
        fill: value outside the scan, in stored (raw) units.
        Returns the values in stored units, plus slope and intercept to turn them into HU.
    """
    raw, slope, inter, spacing = load_NIfTI_volume(path)
    offsets = (np.arange(size) - (size - 1) / 2) * step_mm
    grid = np.meshgrid(*[centre[a] + offsets / spacing[a] for a in range(3)], indexing="ij")
    values = ndimage.map_coordinates(raw, grid, order=order, mode="constant", cval=fill, output=np.float32)
    return values, slope, inter

def hu_box(path, centre, step_mm, size, hu_range):
    """
        CT box in HU, clipped to hu_range so bone and air do not dominate the match. Outside the scan
    """
    _, slope, inter, _ = load_NIfTI_volume(path)
    values, _, _ = sample_box(path, centre, step_mm, size, order=1, fill=(-1024 - inter) / slope)
    return np.clip(values * slope + inter, *hu_range)

def label_box(path, centre, step_mm, size):
    """Label box (nearest voxel, outside the scan = 0 = background)."""
    values, _, _ = sample_box(path, centre, step_mm, size, order=0, fill=0)
    return values.astype(np.int16)


# 2. Which baseline voxels the match is measuered on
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

# 3. SimpleITK
def to_sitk_image(array, step_mm, dtype=sitk.sitkFloat32):
    """
        numpy cube -> SimpleITK image.
        SimpleITK reads numpy arrays as (z, y, x), so the axes are reversed first: the image then has our axis order.
        The origin (position of the first voxel) is set so that the cube CENTRE is the physical point (0, 0, 0).
    """
    reversed_axes = np.ascontiguousarray(array.transpose(2, 1, 0))
    image = sitk.Cast(sitk.GetImageFromArray(reversed_axes), dtype)
    image.SetSpacing([step_mm] * 3)
    half_width_mm = (array.shape[0] - 1) / 2 * step_mm
    image.SetOrigin([-half_width_mm] * 3)
    return image

def single_threaded(reg, settings):
    """
        With several threads, the random metric samples are summed in a different order on every run, so the same
        lesion got a slightly (sometimes very) different start point each time. One thread = same result every run.
    """
    threads = settings.get("threads")
    if threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)    # also the smoothing / resampling filters
        if hasattr(reg, "SetNumberOfThreads"):
            reg.SetNumberOfThreads(threads)
    return reg

def metric_value(fixed, moving, mask, transform, settings):
    """Image mismatch (Mattes mutual information, lower = better) for one transform, without optimising."""
    reg = single_threaded(sitk.ImageRegistrationMethod(), settings)
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricFixedMask(mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(transform)
    return reg.MetricEvaluate(fixed, moving)

def register(fixed, moving, mask, settings):
    """Find the transform (baseline box mm -> follow-up box mm) that best matches the two boxes."""
    transform = sitk.AffineTransform(3) if settings["transform"] == "affine" else sitk.Euler3DTransform()
    transform.SetCenter((0.0, 0.0, 0.0))

    reg = single_threaded(sitk.ImageRegistrationMethod(), settings)
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(settings["sampling"], seed=0)
    reg.SetMetricFixedMask(mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, 
        minStep=0.05, 
        numberOfIterations=200,
        relaxationFactor=0.7
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(transform, inPlace=False)
    return reg.Execute(fixed, moving)

def refine_point(bl_ct, fu_ct, bl_lesions, bl_organs, bl_voxel, start_voxel, host, settings, details=None):
    """
        Paths of the baseline CT, follow-up CT, baseline lesion labels and baseline TotalSegmentator labels, the
        baseline lesion centre and the follow-up start point (voxel indices), and the host organ label (or None).
        Returns (refined start point as a follow-up voxel index, status). status is "local" if the result was
        used, otherwise why it was rejected (the old start point is returned then).
        details: optional dict, filled with what the registration found (before/after match, shift in mm, voxel
        spacing) even when the result is rejected, so other acceptance rules can be tried later without re-running.
    """
    details = {} if details is None else details
    step = settings["step_mm"]
    n_fixed = int(round(settings["fixed_mm"] / step))
    n_moving = int(round(settings["moving_mm"] / step))

    hu_range = settings["lung_hu_range"] if host in settings.get("lung_organs", []) else settings["hu_range"]
    fixed_np = hu_box(bl_ct, bl_voxel, step, n_fixed, hu_range)
    moving_np = hu_box(fu_ct, start_voxel, step, n_moving, hu_range)
    lesions = label_box(bl_lesions, bl_voxel, step, n_fixed)
    organs_centre = mm_to_voxel(bl_organs, voxel_to_mm(bl_ct, bl_voxel))   # the TS mask may use its own grid
    organs = label_box(bl_organs, organs_centre, step, n_fixed)
    mask_np = fixed_mask(lesions, organs, host, step, settings)
    if mask_np.sum() < settings["min_mask_voxels"]:
        return start_voxel, "rejected: too little tissue"

    fixed, moving = to_sitk_image(fixed_np, step), to_sitk_image(moving_np, step)
    mask = to_sitk_image(mask_np.astype(np.uint8), step, sitk.sitkUInt8)
    try:
        transform = register(fixed, moving, mask, settings)
        before = metric_value(fixed, moving, mask, sitk.TranslationTransform(3), settings)
        after = metric_value(fixed, moving, mask, transform, settings)
    except RuntimeError:                                     # e.g. too few samples inside the moving box
        return start_voxel, "rejected: registration failed"

    shift_mm = np.array(transform.TransformPoint((0.0, 0.0, 0.0)))   # where the lesion centre went
    spacing = load_NIfTI_volume(fu_ct)[3]
    details.update(before=float(before), after=float(after), shift_mm=shift_mm.tolist(),
                   spacing=np.asarray(spacing, dtype=float).tolist())
    if np.linalg.norm(shift_mm) > settings["max_correction_mm"]:
        return start_voxel, "rejected: too far"
    if after >= before:
        return start_voxel, "rejected: no better match"
    return start_voxel + shift_mm / spacing, "local"

def refine_start(row, start_voxel, host, settings, details=None):
    """refine_point for one row of the lesion table."""
    return refine_point(
        get_ct_scan_path(row.pid, "BL", row.img_bl),
        get_ct_scan_path(row.pid, "FU", row.img_fu),
        get_ct_scan_path(row.pid, "BL", row.img_bl, "mask"),
        get_segmented_images_path(row.pid, "BL", row.img_bl),
        np.asarray(row.bl, dtype=float), np.asarray(start_voxel, dtype=float), host, settings, details,
    )
