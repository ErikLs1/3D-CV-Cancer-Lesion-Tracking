"""Reusable code for lesion tracking.

    configuration.py    settings of the final model: paths, geometry, start point and detector settings
    crop_keys.py        names of the arrays in the cached crops and dataset items
    helpers.py          file names, reading scans, voxel <-> mm, error metrics, running jobs on several GPUs

    preprocessing/      lesion table and split (dataset), TotalSegmentator (segmentation), landmark start point
                        (landmark_registration), uniGradICON start point (registration), crops, CT normalisation
    model/              frozen nnFoundation encoder, template matching, fusion, heatmap grid and head
    training/           head training, lesion detector, evaluation, sanity checks
    analysis/           plots
"""
