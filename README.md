# 3D Cancer Lesion Tracking in Whole-Body CT

**Team**: Erik Lihhats, Zafarzhon Irismetov, Zeeshan Ali, Fidan Ahadova

**Project owner**: Dmytro Fishman, [Better Medicine](https://bettermedicine.ai)

**Dataset** [1]: https://www.nature.com/articles/s41597-026-07466-y (data: https://fdat.uni-tuebingen.de/records/75kj1-64747)

**Description**:

Given two CT scans of the same patient and the known location of a lesion in the first scan, train a model to predict the location of that lesion in the follow-up scan. Possible approaches include predicting the 3D displacement (Δx, Δy, Δz) or a probability heatmap of the follow-up location. The task focuses on lesion localisation, not segmentation.

Use the public longitudinal CT dataset linked below. Confirm how corresponding lesions across scans are identified, compare with a simple localisation baseline, and evaluate on held-out patients. Agree how to handle lesions that are not visible at follow-up.

# File structure

```
main.ipynb                     the whole pipeline
lesion_tracking/
├── configuration.py           settings of the final model
├── crop_keys.py               names of the arrays in the cached crops
├── helpers.py                 reading scans, error metrics, parallelisation
├── preprocessing/             dataset and split, segmentator, start point,
│                              normalisation, crops
├── model/                     encoder, template matching, fusion, heatmap head
├── training/                  lesion detector, training, evaluation and statistics
└── analysis/                  learning curves and example lesion plots
docs/
├── Architecture.md            full pipeline, step by step
├── analysis/
│   ├── start_point_analysis.md   analysis of start point approach selection
│   ├── model_analysis.md         what each part of the model adds
│   └── tried_approaches.md       other start point and model options that were researched
└── results/
    ├── start_point/           results of each start point version
    └── model/                 results of each model version
```

# Introduction

## Approach in short

The model gets only the two CT scans and one click on the lesion in the baseline scan. It works in two
stages (full pipeline in [docs/Architecture.md](docs/Architecture.md)):

1. **Start point** - a first guess of where the lesion is in the follow-up, TotalSegmentator [2] organ landmarks give a
   rough position, and uniGradICON [3] (a pretrained deformable registration network) refines it and gives us geometrical position.
2. **Heatmap model** - a crop around the click and a crop around the start point go through a frozen nnFoundation [4]
   encoder (nnU-Net architecture [5]). Template matching [6], a lesion detector and the distance to the start point are
   combined by a small trained head [7] into a heatmap. Its peak is the predicted lesion centre.

## Dataset and split

The split is by patient: every patient is in exactly one of train, validation or test.

| Split      | Patients | Lesions | Used for                                                                    |
| ---------- | -------- | ------- | --------------------------------------------------------------------------- |
| Train      | 219      | 1953    | training the detector and the heatmap head; 5-fold patient cross-validation |
| Validation | 26       | 182     | every model decision (settings, best epoch, which parts to keep)            |
| Test       | 29       | 276     | final evaluation only                                                       |

The training split has 1959 usable lesions; 6 are dropped for training because their start point is at the scan edge
or no training window can hold their centre.

**How lesions are matched across scans.** The dataset gives every lesion the same id in the baseline and follow-up
lesion masks and in the per-patient CSV. The CSV also gives the lesion centre in both scans, the
organ, and how the lesion changed between the scans. The true follow-up centre is the
answer the model is scored against.

## Which lesions are used

- **Only unchanged lesions**. Lesions that split, merge, appear or disappear are left out, so lesions not visible at follow-up are excluded
- **Only clear links**: lesions whose baseline - follow-up link the dataset marks as unclear are left out.
- **Filtered patients** that the dataset lists as corrupted ([autoPET IV](https://autopet-iv.grand-challenge.org/dataset/) [16]) are left out.
- The dataset's own registration point is used only as a comparison baseline, never as a model input.

## Evaluation

All errors are measured in millimetres between the predicted point and the true follow-up lesion centre.

| Metric                | Meaning                                                                                            |
| --------------------- | -------------------------------------------------------------------------------------------------- |
| Median error          | median distance between the predicted point and the true centre                                    |
| CPM@k (within k mm)   | share of lesions whose predicted point is at most k mm from the true centre (k = 5, 10, 20)        |
| Hit                   | the predicted point lies inside the follow-up mask of the right lesion                             |
| Inside another lesion | the predicted point lies inside the mask of a different lesion (the model picked the wrong lesion) |

- Validation and test lesions get only what a user would give: the two scans and one click. Each lesion gets its own
  registration, so no other lesion is used.

# Final model performance

## Crops

| Lesions true center                   | Our start point (train) | Official registration (train) | Our start point (val) | Official registration (val) | Our start point (test) | Official registration (test) |
| ------------------------------------- | ----------------------- | ----------------------------- | --------------------- | --------------------------- | ---------------------- | ---------------------------- |
| Lesions                               | 1953                    | 1953                          | 182                   | 182                         | 276                    | 276                          |
| Median distance                       | 2.2 mm                  | 4.2 mm                        | 3.5 mm                | 8.7 mm                      | 2.4 mm                 | 4.5 mm                       |
| within 10 mm                          | 89.7%                   | 73.7%                         | 75.8%                 | 51.1%                       | 87.3%                  | 77.2%                        |
| within 16 mm (largest training shift) | 94.7%                   | 84.1%                         | –                     | 63.2%                       | –                      | 88.0%                        |
| inside the 96 mm window               | 99.9%                   | 97.6%                         | 99.5%                 | 95.6%                       | 99.3%                  | 99.3%                        |

## Model Results

| Metric                  | Val: start point | Val: model | Test: start point | Test: model |
| ----------------------- | ---------------- | ---------- | ----------------- | ----------- |
| Median error            | 3.5 mm           | **1.9 mm** | 2.4 mm            | **1.3 mm**  |
| Within 5 mm (CPM@5)     | 59.9%            | **77.5%**  | 73.6%             | **80.1%**   |
| Within 10 mm (CPM@10)   | 75.8%            | **86.3%**  | 87.3%             | 88.4%       |
| Within 20 mm (CPM@20)   | 91.8%            | 92.3%      | 96.0%             | 95.7%       |
| Hit (inside the lesion) | 68.1%            | **84.6%**  | 67.8%             | **81.9%**   |
| Inside another lesion   | 2.2%             | 4.4%       | 0.4%              | 4.0%        |

### Confidence intervals

Confidence intervals from a patient bootstrap: the patients are resampled 10,000 times and the
metric is recomputed each time.

| Metric                                  | Validation (26 patients) | Test (29 patients)  |
| --------------------------------------- | ------------------------ | ------------------- |
| Hit                                     | 84.6% (80.7 – 91.1)      | 81.9% (74.6 – 88.2) |
| Hit gain over the start point           | +16.5 (8.0 – 27.2)       | +14.1 (8.2 – 20.5)  |
| Median error drop (start point → model) | 1.6 mm (0.6 – 2.9)       | 1.2 mm (0.7 – 1.8)  |
| CPM@5 gain over the start point         | +17.6 (8.8 – 28.8)       | +6.5 (1.0 – 13.5)   |
| CPM@10 gain over the start point        | +10.4 (4.1 – 17.3)       | +1.1 (-3.0 – 5.8)   |

- The model clearly beats the start point. More hits and a lower median error on both splits.

### By organ (validation)

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 | Start point CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ | ------------------ |
| Lung               | 55      | 49   | 89.1  | 0.8 mm       | 90.9  | 90.9   | 76.4               |
| Liver              | 40      | 31   | 77.5  | 2.5 mm       | 80.0  | 90.0   | 65.0               |
| Lymph node         | 37      | 35   | 94.6  | 1.5 mm       | 75.7  | 89.2   | 91.9               |
| Soft tissue / Skin | 37      | 27   | 73.0  | 4.5 mm       | 54.1  | 70.3   | 67.6               |
| Others             | 7       | 6    | 85.7  | 3.4 mm       | 71.4  | 100    | 71.4               |
| Skeleton           | 5       | 5    | 100   | 2.1 mm       | 80.0  | 80.0   | 100                |
| Unclear            | 1       | 1    | 100   | 1.4 mm       | 100   | 100    | 100                |

### By organ (test)

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 | Start point CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ | ------------------ |
| Lung               | 103     | 94   | 91.3  | 0.9 mm       | 93.2  | 95.1   | 90.3               |
| Lymph node         | 64      | 55   | 85.9  | 1.9 mm       | 79.7  | 89.1   | 92.2               |
| Soft tissue / Skin | 40      | 33   | 82.5  | 0.9 mm       | 82.5  | 90.0   | 87.5               |
| Liver              | 24      | 20   | 83.3  | 2.4 mm       | 75.0  | 91.7   | 95.8               |
| Others             | 24      | 13   | 54.2  | 6.3 mm       | 45.8  | 58.3   | 54.2               |
| Spleen             | 8       | 4    | 50.0  | 2.5 mm       | 75.0  | 87.5   | 100                |
| Skeleton           | 5       | 4    | 80.0  | 2.5 mm       | 80.0  | 80.0   | 80.0               |
| Unclear            | 5       | 2    | 40.0  | 5.0 mm       | 40.0  | 100    | 100                |
| CNS                | 2       | 0    | 0     | 992 mm       | 0     | 0      | 0                  |
| Adrenals           | 1       | 1    | 100   | 8.2 mm       | 0     | 100    | 100                |

- The 2 CNS lesions (one patient) are missed by about 99 cm: the baseline scan shows only the head, so the start point
  lands outside the follow-up scan. This one patient raises the test mean error to 11 mm, which is why the tables
  report the median.

## Off-centre clicks

A real user does not click the exact lesion centre. Validation and test were run again with the click moved to a random
voxel of the baseline lesion mask:

- **Centre** - the exact lesion centre.
- **Inner** - a random voxel of the inner part of the lesion. Here we assume the user aims at the middle (optimistic).
- **Random** - a random voxel anywhere in the lesion. We assume that user clicks at random position in the lesion (pessimistic).

The model was trained only with centre clicks.

| Metric                           | Val: centre  | Val: inner   | Val: random  | Test: centre | Test: inner  | Test: random |
| -------------------------------- | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ |
| Median click offset from centre  | 0            | 3.2 mm       | 4.8 mm       | 0            | 2.4 mm       | 3.0 mm       |
| Start point hit                  | 68.1%        | 58.2%        | 48.4%        | 67.8%        | 55.1%        | 51.8%        |
| **Model hit**                    | **84.6%**    | **84.1%**    | **82.4%**    | **81.9%**    | **78.6%**    | **76.1%**    |
| Model hit, 95% CI                | 80.7 – 91.1  | 79.8 – 90.8  | 76.6 – 90.5  | 74.6 – 88.2  | 70.9 – 85.9  | 67.5 – 84.1  |
| Hit gain over the start point    | +16.5        | +25.8        | +34.1        | +14.1        | +23.6        | +24.3        |
| Start point → model median error | 3.5 → 1.9 mm | 6.0 → 3.1 mm | 8.0 → 3.9 mm | 2.4 → 1.3 mm | 3.9 → 1.8 mm | 4.6 → 2.1 mm |
| Inside another lesion            | 4.4%         | 3.8%         | 3.8%         | 4.0%         | 4.7%         | 4.0%         |

- **The hit drops by 0.5 – 6 points.** Test with random clicks is the worst case: 81.9% → 76.1%.
- **The start point suffers far more.** It carries the click error straight into the follow-up.
  The model corrects most of it, so its gain over the start point grows from about +15 to +24 – 34.
- **Test drops more than validation.** 69% of test lesions are smaller than 10 mm (validation: 43%), mostly lung
  nodules and lymph nodes. In a small lesion a 3 mm offset is already near the edge, and a hit has to land inside a
  small mask. Lymph nodes lose the most (test hit 85.9% → 75.0%). The rest of the gap between the splits is within
  noise. So smaller hitrate on the test set can be explained with bigger amount of the smaller lesions.

# Current model drawbacks

### Start point far off

- When the start point is more than 10 mm off, hit drops to 52.3% on val (44 lesions) and 42.9% on test (35 lesions),
  against 94.9% and 87.6% for the rest.
- The model still rescues some of them (the start point alone hits only 9.1% and 2.9%), but these need a better start
  point.

### Soft tissue / skin is the weakest organ on validation

- Hit 73.0%, CPM@10 70.3%, barely better than the start point (67.6%), and 10.8% land inside another lesion.
- These lesions have no host organ, so the start point is the least accurate there (median 6.5 mm).

### Trained only with centre clicks

- With off-centre clicks the test hit drops from 81.9% to 78.6% (inner) and 76.1% (random). This can be explain with unequal split of smal lesions therefore if we even out the dataset then the results will be more similar to the validation.
- Training with random clicks would likely close part of this gap.

# Conclusion

- **The start point alone already beats the official registration.** Landmarks plus uniGradICON bring the start point
  to a median of 2.4 mm on test (official registration: 4.5 mm), with 87.3% of lesions within 10 mm (77.2%).
- **The model puts the point inside the lesion far more often than the start point.** Test hit goes from 67.8% to
  81.9% (gain +14.1, 95% CI 8.2 – 20.5), validation from 68.1% to 84.6%. It also nearly halves the median error (val
  3.5 → 1.9 mm, test 2.4 → 1.3 mm; the test drop of 1.2 mm has a 95% CI of 0.7 – 1.8 mm).
- **It holds up with real clicks.** With clicks off the lesion centre the test hit is 76.1 – 78.6%, and the gain over
  the start point grows to about +24, because the model corrects most of the click error.
- **The lesion detector matters most.** Removing it costs 14.3 hit points on validation. The mask-weighted target
  (+3.3) and the distance channel also help. Template matching and the random crop shift add a
  little.
- **The remaining errors come mostly from the start point.** When the start point is more than 10 mm off, the hit
  drops to 43-52% (against 88-95% for the rest). On test the share within 10 mm stays about the same as for the start
  point (CPM@10 gain +1.1, 95% CI -3.0 – 5.8): the model rescues part of the far starts but moves a few near ones away.
- **The model's own failure is picking a neighbouring lesion.** It lands inside a different lesion for 4.0% of test
  lesions, against 0.4% for the start point. A likely cause is the lesion detector: it marks every lesion, not only
  the tracked one.
- **Lesions not visible at follow-up are out of scope.** They are excluded from the data, and the model always returns
  a point. A deployed tool would also need a way to say "this lesion is gone".

# References

[1] S. Gatidis et al., "A longitudinal whole-body CT dataset with manually annotated tumor lesions," _Scientific
Data_, vol. 13, Art. no. 1139, 2026. [Online]. Available: https://www.nature.com/articles/s41597-026-07466-y.
Data: https://fdat.uni-tuebingen.de/records/75kj1-64747

[2] J. Wasserthal et al., "TotalSegmentator: Robust segmentation of 104 anatomic structures in CT images," _Radiology:
Artificial Intelligence_, vol. 5, no. 5, Art. no. e230024, 2023. Code: https://github.com/wasserth/TotalSegmentator

[3] L. Tian et al., "uniGradICON: A foundation model for medical image registration," in _Proc. Int. Conf. Medical Image
Computing and Computer-Assisted Intervention (MICCAI)_, 2024, arXiv:2403.05780. Code:
https://github.com/uncbiag/uniGradICON

[4] C. U. Harsy et al., "nnFoundation: 3D foundation models for radiology," arXiv:2609.26924, 2026.

[5] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, "nnU-Net: A self-configuring method for
deep learning-based biomedical image segmentation," _Nature Methods_, vol. 18, no. 2, pp. 203-211, 2021. Code:
https://github.com/MIC-DKFZ/dynamic-network-architectures

[6] K. Yan et al., "SAM: Self-supervised learning of pixel-wise anatomical embeddings in radiological images,"
_IEEE Transactions on Medical Imaging_, 2022, doi: 10.1109/TMI.2022.3169003.

[7] G. J. Zhou, K. Song, R. Lin, and H. Zeng, "RadPose: ISAC-based RF 3D human pose estimation," in _Proc. IEEE/CVF
Winter Conf. Applications of Computer Vision (WACV)_, 2027, arXiv:2611.01400.

[8] M. Rokuss et al., "LesionLocator: Zero-shot universal tumor segmentation and tracking in 3D whole-body imaging," in
_Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)_, 2025, arXiv:2502.20985. Code:
https://github.com/MIC-DKFZ/LesionLocator

[9] J. Cai et al., "Deep lesion tracker: Monitoring lesions in 4D longitudinal imaging studies," in _Proc. IEEE/CVF
Conf. Computer Vision and Pattern Recognition (CVPR)_, 2021, arXiv:2012.04872. Code: https://github.com/JimmyCai91/DLT

[10] Y. Kirchhoff et al., "Exploiting longitudinal context in clinician-verified interactive lesion tracking," in _Proc.
Int. Conf. Medical Image Computing and Computer-Assisted Intervention (MICCAI)_, 2026, arXiv:2605.23118.

[11] Y. Kirchhoff, M. Rokuss, F. Isensee, and K. H. Maier-Hein, "Promptable longitudinal lesion segmentation in
whole-body CT," arXiv:2509.00613, 2025.

[12] M. Rokuss et al., "Longitudinal segmentation of MS lesions via temporal difference weighting," in _Proc. MICCAI
Workshop on Longitudinal Disease Tracking and Modelling (LDTM)_, 2024, arXiv:2409.13416.

[13] F. Isensee et al., "nnU-Net revisited: A call for rigorous validation in 3D medical image segmentation," in _Proc.
Int. Conf. Medical Image Computing and Computer-Assisted Intervention (MICCAI)_, 2024, arXiv:2404.09556.

[14] Ö. Çiçek, A. Abdulkadir, S. S. Lienkamp, T. Brox, and O. Ronneberger, "3D U-Net: Learning dense volumetric
segmentation from sparse annotation," in _Proc. Int. Conf. Medical Image Computing and Computer-Assisted Intervention
(MICCAI)_, 2016, arXiv:1606.06650.

[15] A. Hatamizadeh, V. Nath, Y. Tang, D. Yang, H. Roth, and D. Xu, "Swin UNETR: Swin transformers for semantic
segmentation of brain tumors in MRI images," arXiv:2201.01266, 2022.

[16] "autoPET IV challenge: Dataset," Grand Challenge. [Online]. Available:
https://autopet-iv.grand-challenge.org/dataset/. Accessed: Dec. 7, 2026.

# AI assistance

Claude (Opus 5.5) and ChatGPT (GPT-6.2) were used for assistance in writing the implementation, documentation and brainstorming model
improvements. All final decisions and analysis were made by the authors.
