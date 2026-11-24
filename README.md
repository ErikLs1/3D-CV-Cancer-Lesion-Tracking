# Lesion tracking with a frozen nnFoundation encoder

## Prerequisites

### 1. Python and PyTorch

|         | version    |
| ------- | ---------- |
| Python  | 3.12       |
| PyTorch | 2.8.0      |
| GPU     | Tesla V100 |

PyTorch and Python need to be updated since TotalSegmentator user newer versions.

```bash
pip install --user torch==2.8.0
pip install --user dynamic_network_architectures nibabel numpy scipy pandas matplotlib tqdm huggingface_hub
```

### 2. nnFoundationCNN encoder

```bash
hf download MIC-DKFZ/nnFoundationCNN checkpoint_final.pth \
    --local-dir /gpfs/helios/home/lihhats/longitudinal_ct_project/nnFoundationCNN
```

### Memory (RAM)

If any step like segmenation or cutting out crops runs out of RAM, it stops with a message that says so. Run it again with fewer workers or request more RAM. Finished masks and crops are kept, so it continues where it stopped.

| Step             | Setting in main.ipynb           | RAM per worker          | Example               |
| ---------------- | ------------------------------- | ----------------------- | --------------------- |
| TotalSegmentator | `segment_scans(..., workers=1)` | not measured yet        | 1 worker around 12 GB |
| Cutting crops    | `cache_lesions(..., workers=8)` | about 2-4 GB (estimate) | 8 workers -> 16-32 GB |

## CT values (Hounsfield units, HU)

The crops are stored in HU.

| Tissue                                 | HU           |
| -------------------------------------- | ------------ |
| Air                                    | about -1000  |
| Lung (aerated)                         | -900 to -500 |
| Fat                                    | -120 to -60  |
| Water                                  | 0            |
| Soft tissue, muscle                    | 20 to 60     |
| Liver (without contrast)               | 40 to 60     |
| Blood                                  | 30 to 45     |
| Organs and vessels with contrast agent | 100 to 300   |
| Bone                                   | 300 to 2000+ |

## Crops

Every crop is resampled to 1 mm voxels.

- **Baseline crop** - 96 mm cube, the lesion is in the middle.
- **Follow-up crop** - 128 mm cube stored, the start point is in the middle. The model sees a 96 mm window of it: in training the window is shifted randomly by up to 16 mm (`max_shift_mm`), in validation it is centred on the start point.

How far the start point is from the true follow-up lesion centre:

| Lesions with the true centre ...      | Our train start point | Official registration (train) | Our val start point | Official registration (val) |
| ------------------------------------- | --------------------- | ----------------------------- | ------------------- | --------------------------- |
| Lesions                               | 1953                  | 1953                          | 182                 | 182                         |
| Median distance                       | 2.2 mm                | 4.2 mm                        | 3.7 mm              | 8.7 mm                      |
| within 10 mm                          | 89.7%                 | 73.7%                         | 76.4%               | 51.1%                       |
| within 16 mm (largest training shift) | 94.7%                 | 84.1%                         | 86.8%               | 63.2%                       |
| inside the 96 mm window               | 99.9%                 | 97.6%                         | 99.5%               | 95.6%                       |

- The official registration is only used for comparison, never as model input.

# Current best model performance

uniGradICON start point + lesion detector v3 + heatmap head.
Trained on the full training data (1,953 lesions), evaluated on the validation data (182 lesions, 26 patients).
Details: [docs/results/model/model_performance_v6.md](docs/results/model/model_performance_v6.md).

| Metric                  | Official registration | Our start point | Start point + our model |
|-------------------------|-----------------------|-----------------|-------------------------|
| Median error            | 8.7 mm                | 3.7 mm          | **1.8 mm**              |
| Within 5 mm (CPM@5)     | 40.1%                 | 59.9%           | **77.5%**               |
| Within 10 mm (CPM@10)   | 51.1%                 | 76.4%           | **86.8%**               |
| Within 20 mm (CPM@20)   | 69.2%                 | 91.2%           | **92.9%**               |
| Hit (inside the lesion) | -                     | –               | **84.6%** (154 / 182)   |
| Inside another lesion   | –                     | –               | 3.8%                    |

The official registration is not used as the model input, it is only used for comparison.
Model vs its own start point (patient bootstrap): CPM@10 +10.4 points (95% CI 3.4..17.5), median 1.8 mm lower (CI 0.6..2.8).

### By organ

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 | Start point CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ | ------------------ |
| Lung               | 55      | 49   | 89.1  | 0.8 mm       | 90.9  | 90.9   | 76.4               |
| Liver              | 40      | 31   | 77.5  | 2.4 mm       | 82.5  | 92.5   | 67.5               |
| Lymph node         | 37      | 35   | 94.6  | 1.5 mm       | 78.4  | 89.2   | 91.9               |
| Soft tissue / Skin | 37      | 27   | 73.0  | 4.5 mm       | 51.4  | 70.3   | 67.6               |
| Others             | 7       | 6    | 85.7  | 3.4 mm       | 71.4  | 100    | 71.4               |
| Skeleton           | 5       | 5    | 100   | 2.1 mm       | 80.0  | 80.0   | 100                |
| Unclear            | 1       | 1    | 100   | 1.4 mm       | 100   | 100    | 100                |

### Validation, cross-validation and test

| Hit %          | Validation (182) | 5-fold CV on train (1953) | Test (276, 29 patients) |
| -------------- | ---------------- | ------------------------- | ----------------------- |
| Model v6       | 84.6             | 88.9                      | 81.9                    |

- Choices are made on validation and cross-validation. The test set is locked and has been looked at twice (model v5 and v6), so it is not used for any further choices.

# Current model drawbacks

### Start point far off

- 43 of 182 val lesions (24%) have a start point more than 10 mm away. Their hit is only 53.5% (11.6% land inside another lesion), against 94.2% for the rest.
- The model cannot find lesions far from the start point by itself, so these have to be fixed by the start point.

### Soft tissue / skin is the weakest organ

- Hit 73.0%, CPM@10 70.3%, barely better than the start point (67.6%), and 8.1% land inside another lesion.
- These lesions have no host organ, so the start point is the least accurate there (median 6.3 mm).

### Remaining misses (cross-validation, 217 misses on 1953 lesions)

| Miss type                                   | % of all lesions |
| ------------------------------------------- | ---------------- |
| Far (> 5 mm from the lesion)                | 4.4              |
| Inside another lesion                       | 2.9              |
| Near, lesion not marked by the detector     | 2.5              |
| Near, lesion marked by the detector         | 1.3              |

- Most far misses have a start point more than 10 mm off.
- Liver is no longer the weakest organ (hit 35% → 77.5% on val) since the lesion detector was added.
