"""Reusable code for lesion tracking.

    config.py         fixed settings: paths, crop/model geometry, column and array names
    helpers.py        file names, reading scans, voxel <-> mm, error metrics
    encoder.py        the frozen, pretrained nnFoundation encoder
    segmentation.py   TotalSegmentator masks -> organ landmarks
    stage1.py         organ landmarks -> follow-up start point of each lesion
    crops.py          cutting and caching the CT crops
    normalisation.py  CT intensity normalisation
"""