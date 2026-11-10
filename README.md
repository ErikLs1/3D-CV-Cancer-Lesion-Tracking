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

# Lesion tracking pipeline

- **TotalSegmentator** - gives us organ masks with organ labels (liver, lungs, kidneys, bones and so on) in both scans. The organ centres are the landmarks used to compare the two scans, the host organ of a lesion is looked up in these masks, and local registration uses the organ mask to decide which tissue to match on.

- **Whole-body landmark registration** - compares where the organ centres are in both scans and moves the lesion the same way. It gives a rough first guess for every lesion, and it is the only start point for lesions that do not sit in an organ (lymph nodes, bone, soft tissue).

- **Host organ shift** - if the lesion sits in an organ, it moves exactly as much as that organ's centre moved. This is needed because organs move on their own between scans, for example because of breathing, a differently filled stomach or bladder, or a different patient position.

- **Local registration (box around the lesion)** - starts from the point given by the host organ shift or the landmark registration and aligns the CT in a small box around the lesion between the two scans. It corrects movement inside an organ that organ centres cannot see. It only searches a small area (up to about 25 mm), which is why it needs the earlier steps to bring it close first. Lung lesions are skipped because it does not help there. (Gave the biggest improvement in the start point accuracy)

- **Crops + normalisation** - now that we have a start point, we cut a box around the lesion in the baseline and a box around the start point in the follow-up, and normalise the CT values. This tells the model: the lesion is probably somewhere in this box. It is not certain, so during training the box is shifted randomly, so the model learns not to trust the start point blindly.

- **Encoder (nnFoundation)** - a large pretrained network, kept frozen (not trained by us), that turns both crops into feature maps at several resolutions describing what the tissue looks like.

- **Template matching** - slides the features of the baseline lesion and its surroundings over the follow-up features and gives a "looks like our lesion" score at every position. It answers the question: where in the follow-up does it look like the baseline lesion? The score is higher where it looks similar and lower elsewhere.

- **Feature fusion + distance channel** - combines three clues for every position: the follow-up features (what is there), the similarity map from matching (how much it looks like our lesion) and the distance to the start point (where the registration expects it). It answers the question: what do all the clues together say about each position? Matching produces one clue, fusion combines all clues.

- **Heatmap head** - the only part we train. It turns the combined clues into one heatmap of where the lesion centre is likely to be, and the highest peak (refined slightly) is the final prediction.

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

How far the start point (the crop centre) is from the true follow-up lesion centre:

| Lesions with the true centre ...      | Our train start point | Given registration start point | Val start point | Given registration Val start point |
| ------------------------------------- | --------------------- | ------------------------------ | --------------- | ---------------------------------- |
| Lesions                               | 1948                  | 1948                           | 182             | 182                                |
| Median distance                       | 4.8 mm                | 4.2 mm                         | 6.9 mm          | 8.7 mm                             |
| within 10 mm                          | 79.6%                 | 73.9%                          | 67.6%           | 51.1%                              |
| within 16 mm (largest training shift) | 90.0%                 | 84.2%                          | 83.0%           | 63.2%                              |
| inside the 96 mm window               | 99.7%                 | 97.7%                          | 97.8%           | 95.6%                              |

- The official registration is only used for comparison, never as model input.

# Current best model peroformance

Run on full training (1,946 lesions, 219 patients) and validation data (182 lesions, 26 patients).

| Metric                  | Paper registration start point | Our start point | Start point + our model |
| ----------------------- | ------------------------------ | --------------- | ----------------------- |
| Median error            | 8.7 mm                         | 6.8 mm          | **4.6 mm**              |
| Within 5 mm (CPM@5)     | 40.1%                          | 31.9%           | **53.8%**               |
| Within 10 mm (CPM@10)   | 51.1%                          | 68.7%           | **76.4%**               |
| Within 20 mm (CPM@20)   | 69.2%                          | 86.8%           | **89.0%**               |
| Hit (inside the lesion) | –                              | –               | **67.0%** (122 / 182)   |

The the registration provided by the paper is not used as the model input, it is only used for comparison.

### By organ

| Organ              | Lesions | Hits | Hit % | Median error | CPM@5 | CPM@10 |
| ------------------ | ------- | ---- | ----- | ------------ | ----- | ------ |
| Soft tissue / Skin | 37      | 31   | 83.8  | 6.2 mm       | 40.5  | 73.0   |
| Lymph node         | 37      | 30   | 81.1  | 3.5 mm       | 64.9  | 86.5   |
| Lung               | 55      | 37   | 67.3  | 1.2 mm       | 72.7  | 72.7   |
| Liver              | 40      | 14   | 35.0  | 7.0 mm       | 30.0  | 75.0   |
| Skeleton           | 5       | 5    | 100   | 1.9 mm       | 60.0  | 80.0   |
| Others             | 7       | 4    | 57.1  | 5.2 mm       | 42.9  | 71.4   |
| Unclear            | 1       | 1    | 100   | 2.5 mm       | 100   | 100    |

# Current model drawbacks

### Near misses

Distance from the predicted point to the edge of the true follow-up lesion.

| Organ              | Hit     | Miss ≤ 2 mm from edge | Miss 2–5 mm | Miss 5–10 mm | Miss > 10 mm | Total   |
| ------------------ | ------- | --------------------- | ----------- | ------------ | ------------ | ------- |
| Liver              | 12      | 7                     | 8           | 10           | 3            | 40      |
| Lung               | 35      | 3                     | 2           | 0            | 15           | 55      |
| Lymph node         | 28      | 4                     | 3           | 2            | 0            | 37      |
| Soft tissue / Skin | 30      | 1                     | 1           | 1            | 4            | 37      |
| Others             | 2       | 2                     | 2           | 0            | 1            | 7       |
| Skeleton           | 4       | 1                     | 0           | 0            | 0            | 5       |
| Unclear            | 1       | 0                     | 0           | 0            | 0            | 1       |
| **All**            | **112** | **18**                | **16**      | **13**       | **23**       | **182** |

- 70 misses: 18 are within 2 mm and 34 within 5 mm of the edge.
- Missed lesions are smaller: median diameter 9 mm, against 14 mm for hit lesions.
- Only 4 misses landed inside a different lesion.

### Liver is the weakest organ

- Hit is only 30–35%, although 75% of liver predictions are within 10 mm of the centre.
- 25 of the 28 liver misses are within 10 mm of the lesion edge. The model finds the right area but not the lesion itself (low contrast between lesion and liver).
- There was barely no improvement between full run and 150 lesion test run. Solving this problem could increase hitrate by 5-10%

### Lung: precise or far off

- When the model finds a lung lesion it is very precise (median error 1.2 mm).
- But 15 of the 20 lung misses are more than 10 mm from the lesion. The start point was too far off, and local registration does not help in the lung, so it is skipped there.
