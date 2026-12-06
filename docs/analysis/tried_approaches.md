# Tried approaches

## Start point

### TotalSegmentator: full 1.5 mm model vs `--fast` 3 mm model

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
- Switching to the `--fast` model would make segmentation faster without making the start point worse. The time
  saving was not measured.

### uniGradICON second pass

The follow-up cube was centred on the first pass result, and the pass was run again (network only, no instance
optimisation). main-10, all 2135 lesions:

|                      | First pass (kept) | + second pass |
| -------------------- | ----------------- | ------------- |
| Within 10 mm % (all) | 88.5              | 87.0          |
| Median mm (all)      | 2.2               | 2.8           |
| Within 10 mm % (val) | 76.4              | 72.5          |

- 25 lesions crossed into 10 mm, 58 were pushed out.
- Misses > 16 mm went from 0 to only 2.4 % within 10 mm. They are not half-finished moves that a second pass completes:
  its large moves were wrong 73 % of the time.

### Whole-scan uniGradICON

One registration per scan pair over the whole body: the scans were lined up head-to-feet by their slice-intensity
profiles, at ~3 × 3 × 6 mm voxels. main-20, all 2135 lesions, 1 h on 6 GPUs:

| Within 10 mm % | Cube around the lesion (kept) | Whole scan | Landmarks + local registration |
| -------------- | ----------------------------- | ---------- | ------------------------------ |
| Train          | 89.7                          | 81.7       | 81.7                           |
| Val            | 76.4                          | 66.5       | 63.7                           |

- Far misses (> 16 mm, train): median 21.0 → 21.5 mm, so no rescue.
- Best of both per lesion (oracle): only +1.4 train / +3.8 val, and there is no way to pick the better one.
- The profile alignment failed for some pairs (correlation down to -0.64).

### LesionLocator

MIC-DKFZ's pretrained tracker: the baseline mask is tracked into the follow-up (fold 0). main-17, 182 val lesions:

|                                           | Hit %                        |
| ----------------------------------------- | ---------------------------- |
| Our model at the time (main-9)            | 72.0                         |
| LesionLocator alone                       | 47.3                         |
| LesionLocator first, else our model       | 60.4                         |
| Our point snapped onto its mask (≤ 10 mm) | 73.1 (CI -2.9..+6.4 = noise) |

- Its mask was on the right lesion only 52 % of the time.
- ~160 s per scan pair; weights licence non-commercial (CC BY-NC-SA 4.0).

## Model

### Read-out window (`REFINE_CELLS`)

The predicted point is the heatmap peak refined by the weighted mean of the cells around it. Head cross-validation on
1953 training lesions (2026-11-23; the CV code was removed on 2026-11-30, it is in commit `dd6af6e`):

| Cells around the peak | Window                  | Hit %    |
| --------------------- | ----------------------- | -------- |
| 0 (peak only)         | 1 cell                  | 79.4     |
| **1 (kept)**          | 3 × 3 × 3, about ± 2 mm | **83.8** |
| 3                     | 7 × 7 × 7, about ± 6 mm | 82.4     |

3 → 1: +1.4 (CI 0.5..2.3). Wider windows pull the point off small lesions.

### Detector versions

The detector versions and their numbers are in the model performance files ([docs/results/model](../results/model)).
Overall the detector increased the hit rate by 14.3 percentage points and the share within 5 mm by 16.5 points
(component ablation in [model_analysis.md](model_analysis.md)).
