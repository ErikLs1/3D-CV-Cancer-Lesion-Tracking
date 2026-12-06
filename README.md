# 3D Cancer Lesion Tracking in Whole-Body CT

**Team**: Erik Lihhats, Zafarzhon Irismetov, Zeeshan Ali, Fidan Ahadova

**Project owner**: Dmytro Fishman, Better Medicine

**Dataset**: https://www.nature.com/articles/s41597-026-07466-y

**Description**:

Given two CT scans of the same patient and the known location of a lesion in the first scan, train a model to predict the location of that lesion in the follow-up scan. Possible approaches include predicting the 3D displacement (Δx, Δy, Δz) or a probability heatmap of the follow-up location. The task focuses on lesion localisation, not segmentation.

Use the public longitudinal CT dataset linked below. Confirm how corresponding lesions across scans are identified, compare with a simple localisation baseline, and evaluate on held-out patients. Agree how to handle lesions that are not visible at follow-up.

## Crops

Every crop is resampled to 1 mm voxels.

- **Baseline crop** - 96 mm cube, the lesion is in the middle.
- **Follow-up crop** - 128 mm cube stored, the start point is in the middle. The model sees a 96 mm window of it: in training the window is shifted randomly by up to 16 mm (`max_shift_mm`), in validation it is centred on the start point.

How far the start point is from the true follow-up lesion centre:

| Lesions with the true centre ...      | Our train start point | Official registration (train) | Our val start point | Official registration (val) | Our test start point | Official registration (test) |
| ------------------------------------- | --------------------- | ----------------------------- | ------------------- | --------------------------- | -------------------- | ---------------------------- |
| Lesions                               | 1953                  | 1953                          | 182                 | 182                         | 276                  | 276                          |
| Median distance                       | 2.2 mm                | 4.2 mm                        | 3.7 mm              | 8.7 mm                      | 2.5 mm               | 4.5 mm                       |
| within 10 mm                          | 89.7%                 | 73.7%                         | 76.4%               | 51.1%                       | 88.8%                | 77.2%                        |
| within 16 mm (largest training shift) | 94.7%                 | 84.1%                         | 86.8%               | 63.2%                       | 93.8%                | 88.0%                        |
| inside the 96 mm window               | 99.9%                 | 97.6%                         | 99.5%               | 95.6%                       | 99.3%                | 99.3%                        |

- The official registration is only used for comparison, never as model input.

# Final model performance

Trained on the full training data (1,953 lesions). All choices were made on the validation data (182 lesions, 26 patients) and 5-fold cross-validation; the test data (276 lesions, 29 patients) was held out.

| Metric                  | Val: start point | Val: model            | Test: start point | Test: model           |
| ----------------------- | ---------------- | --------------------- | ----------------- | --------------------- |
| Median error            | 3.7 mm           | **1.8 mm**            | 2.5 mm            | **1.3 mm**            |
| Within 5 mm (CPM@5)     | 59.9%            | **77.5%**             | 75.0%             | **79.7%**             |
| Within 10 mm (CPM@10)   | 76.4%            | **86.8%**             | 88.8%             | 88.8%                 |
| Within 20 mm (CPM@20)   | 91.2%            | **92.9%**             | 96.0%             | 95.7%                 |
| Hit (inside the lesion) | –                | **84.6%** (154 / 182) | –                 | **81.9%** (226 / 276) |
| Inside another lesion   | –                | 3.8%                  | –                 | 3.3%                  |

### By organ (validation)

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 | Start point CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ | ------------------ |
| Lung               | 55      | 49   | 89.1  | 0.8 mm       | 90.9  | 90.9   | 76.4               |
| Liver              | 40      | 31   | 77.5  | 2.4 mm       | 82.5  | 92.5   | 67.5               |
| Lymph node         | 37      | 35   | 94.6  | 1.5 mm       | 78.4  | 89.2   | 91.9               |
| Soft tissue / Skin | 37      | 27   | 73.0  | 4.5 mm       | 51.4  | 70.3   | 67.6               |
| Others             | 7       | 6    | 85.7  | 3.4 mm       | 71.4  | 100    | 71.4               |
| Skeleton           | 5       | 5    | 100   | 2.1 mm       | 80.0  | 80.0   | 100                |
| Unclear            | 1       | 1    | 100   | 1.4 mm       | 100   | 100    | 100                |

### By organ (test)

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 | Start point CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ | ------------------ |
| Lung               | 103     | 93   | 90.3  | 0.8 mm       | 92.2  | 95.1   | 90.3               |
| Lymph node         | 64      | 56   | 87.5  | 1.7 mm       | 79.7  | 90.6   | 95.3               |
| Soft tissue / Skin | 40      | 33   | 82.5  | 1.1 mm       | 85.0  | 92.5   | 90.0               |
| Liver              | 24      | 20   | 83.3  | 2.4 mm       | 70.8  | 91.7   | 95.8               |
| Others             | 24      | 12   | 50.0  | 6.0 mm       | 41.7  | 58.3   | 58.3               |
| Spleen             | 8       | 5    | 62.5  | 2.0 mm       | 75.0  | 87.5   | 100                |
| Skeleton           | 5       | 4    | 80.0  | 2.5 mm       | 80.0  | 80.0   | 80.0               |
| Unclear            | 5       | 2    | 40.0  | 4.7 mm       | 60.0  | 80.0   | 100                |
| CNS                | 2       | 0    | 0     | 992 mm       | 0     | 0      | 0                  |
| Adrenals           | 1       | 1    | 100   | 5.3 mm       | 0     | 100    | 100                |

- The 2 CNS lesions (patient af032fbcb0) are both misses, with a start point about 99 cm from the true centre. Their annotations are correct (both centres lie inside their scans and match the lesion masks), so they stay in the test set. Without them the test hit would be ~82.5% (226 / 274).

### What each part adds (validation)

Each row is the head retrained with one part removed ([details](docs/analysis/model_analysis.md)).

| Model                             | Hit       | Median error | CPM@5     | CPM@10    | CPM@20    |
| --------------------------------- | --------- | ------------ | --------- | --------- | --------- |
| Full model                        | **85.2%** | **1.7 mm**   | **78.0%** | **86.8%** | **92.3%** |
| Without detector                  | 70.9%     | 3.4 mm       | 61.5%     | 78.6%     | 91.8%     |
| Without mask-weighted loss        | 81.9%     | 2.2 mm       | 74.7%     | 85.2%     | 92.3%     |
| Without template matching         | 84.1%     | 2.1 mm       | 72.0%     | 85.7%     | 91.2%     |
| Without direct follow-up features | 84.6%     | 1.8 mm       | 76.9%     | 86.3%     | 92.3%     |
| Shift control (1951 lesions)      | 85.2%     | 1.8 mm       | 77.5%     | 86.8%     | 92.3%     |
| Without random crop shift (1951)  | 83.5%     | 1.8 mm       | 74.2%     | 85.7%     | 92.3%     |

- The detector is by far the most important part (hit -14.3 points). The mask-weighted loss is next (-3.3).
- Template matching barely changes the hit but makes the point more precise (CPM@5 -6.0 without it).
- The random crop shift is compared with its own control, which has 2 fewer training lesions.
- Differences of 1-2 points (2-3 lesions) can be training noise. No part changes CPM@20: the far misses come from the start point.

# Current model drawbacks

### Start point far off

- 43 of 182 val lesions (24%) have a start point more than 10 mm away. Their hit is only 53.5% (11.6% land inside another lesion), against 94.2% for the rest. So we could conclude that the closer the start point to the true lesion the less likely we have the false prediction. The further that point the more likely we have a false prediction;
- Test: 31 of 276 lesions (11%) start more than 10 mm away. Their hit is 41.9%, against 86.9% for the rest.
- The model cannot find lesions far from the start point by itself, so these have to be fixed by the start point.

### Baseline and follow-up of different body regions

- Test patient af032fbcb0 has a head-only baseline scan (22 × 22 × 16 cm) and a large follow-up scan (49 × 49 × 80 cm). No organ is a usable landmark in both scans, so the landmark start point falls back to the same scanner coordinates, which lie about 20 cm outside the follow-up scan. uniGradICON fails from there, so the fallback point is used and both CNS lesions are missed.

### The detector marks fewer lesions on test

- The detector marks 81.4% of the tracked test lesions, against 92.3% on validation. "Others" is the weakest (45.8% marked, test hit 50.0%).

### Soft tissue / skin is the weakest organ on validation

- Hit 73.0%, CPM@10 70.3%, barely better than the start point (67.6%), and 8.1% land inside another lesion.
- These lesions have no host organ, so the start point is the least accurate there (median 6.3 mm).

### Remaining misses (cross-validation, 217 misses on 1953 lesions)

| Miss type                               | % of all lesions |
| --------------------------------------- | ---------------- |
| Far (> 5 mm from the lesion)            | 4.4              |
| Inside another lesion                   | 2.9              |
| Near, lesion not marked by the detector | 2.5              |
| Near, lesion marked by the detector     | 1.3              |

- Most far misses have a start point more than 10 mm off.
- Liver is no longer the weakest organ (hit 35% → 77.5% on val) since the lesion detector was added.
