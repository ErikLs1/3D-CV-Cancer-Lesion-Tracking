# Tried approaches

## Start point

### TotalSegmentator (1.5 mm vs 3 mm)

The organ masks only decide the host-organ point, which is where uniGradICON's follow-up cube is centred.
Landmark start point from both mask sets:

| Landmark start     | Median mm | Within 10 mm % | Within 16 mm % |
| ------------------ | --------- | -------------- | -------------- |
| All, 1.5 mm (kept) | 6.6       | 68.4           | 85.1           |
| All, fast          | 6.5       | 68.8           | 85.8           |
| Val, 1.5 mm (kept) | 10.3      | 47.3           | 76.4           |
| Val, fast          | 10.0      | 50.0           | 78.6           |

- The two points are a median 0.68 mm apart;
- The 1.5 mm masks give no better start point;
- **Kept the 1.5 mm model** only because every cache of the final model (start points, uniGradICON, crops, detector,
  head) was built with it;
- Switching to the `--fast` model would make segmentation faster without making the start point worse but saving time on segmentation.

### uniGradICON second pass

The follow-up cube was centred on the first pass result, and the pass was run again:

|                      | First pass (kept) | + second pass |
| -------------------- | ----------------- | ------------- |
| Within 10 mm % (all) | 88.5              | 87.0          |
| Median mm (all)      | 2.2               | 2.8           |
| Within 10 mm % (val) | 76.4              | 72.5          |

- It moved 25 lesions within 10 mm but pushed 58 out.
- It does not fix the far misses: only 2.4 % of start points more than 16 mm off came within 10 mm, and 73 % of its
  large moves were wrong.

### Whole-scan uniGradICON

One registration for the whole body instead of one per lesion. The two scans were first lined up head-to-feet:

| Within 10 mm % | Cube around the lesion (kept) | Whole scan | Landmarks + local registration |
| -------------- | ----------------------------- | ---------- | ------------------------------ |
| Train          | 89.7                          | 81.7       | 81.7                           |
| Val            | 76.4                          | 66.5       | 63.7                           |

- It did not fix the far misses: for start points more than 16 mm off, the median stayed at about 21 mm.
- Even picking the better of the two for every lesion would add only 1.4 % (train) and 3.8 % (val), and at use time
  there is no way to know which one is better.
- For some scan pairs the head-to-feet alignment failed.

### LesionLocator

A pretrained lesion tracker from MIC-DKFZ. It takes the lesion mask from the baseline scan and finds the same lesion in
the follow-up scan:

|                                           | Hit %                        |
| ----------------------------------------- | ---------------------------- |
| Our model at the time                     | 72.0                         |
| LesionLocator alone                       | 47.3                         |
| LesionLocator first, else our model       | 60.4                         |
| Our point snapped onto its mask (≤ 10 mm) | 73.1 (CI -2.9..+6.4 = noise) |

- It found the right lesion only 52 % of the time.
- It is slow (about 160 s per scan pair), and its weights may not be used commercially (CC BY-NC-SA 4.0).

## Model

### Read-out window

The predicted point is the highest cell of the heatmap, moved slightly towards its neighbours by a weighted average.
Results from cross-validation of the heatmap head:

| Cells around the peak | Window                  | Hit %    |
| --------------------- | ----------------------- | -------- |
| 0 (peak only)         | 1 cell                  | 79.4     |
| **1 (kept)**          | 3 × 3 × 3, about ± 2 mm | **83.8** |
| 3                     | 7 × 7 × 7, about ± 6 mm | 82.4     |

The small 3 × 3 × 3 window beats the 7 × 7 × 7 one by 1.4 % (CI 0.5 to 2.3, so a real gain). A wider window pulls the
point off small lesions.

### Detector versions

The detector versions and their numbers are in the model performance files ([docs/results/model](../results/model)).
Overall the detector increased the hit rate by 14.3 percentage points and the share within 5 mm by 16.5 points.
