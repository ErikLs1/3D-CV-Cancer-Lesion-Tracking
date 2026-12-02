# Tried approaches

Settings and ideas that were tested and not kept, with the numbers that decided it. Moved out of
`lesion_tracking/configuration.py` on 2026-12-01 so the config only describes the final model.
Bigger write-ups: [start_point_analysis.md](start_point_analysis.md) (local registration) and
[model_analysis.md](model_analysis.md) (distance channel, CT normalisation).

## Start point

### TotalSegmentator: full 1.5 mm model vs `--fast` 3 mm model

The organ masks only decide the landmark / host-organ point, which is where uniGradICON's follow-up cube is centred.
Landmark start point from both mask sets (2026-12-01, train + val, 2141 lesions; no retraining):

| Landmark start     | Median mm | Within 10 mm % | Within 16 mm % |
| ------------------ | --------- | -------------- | -------------- |
| All, 1.5 mm (kept) | 6.6       | 68.4           | 85.1           |
| All, fast          | 6.5       | 68.8           | 85.8           |
| Val, 1.5 mm (kept) | 10.3      | 47.3           | 76.4           |
| Val, fast          | 10.0      | 50.0           | 78.6           |

- The two points are a median 0.68 mm apart. 349 lesions (16.3 %) moved more than 2 mm, and the start method changed
  for 56.
- The 1.5 mm masks give no better start point. Whether the final uniGradICON point would change was not checked (it
  needs a GPU run for the moved lesions).
- **Kept the 1.5 mm model** only because every cache of the final model (start points, uniGradICON, crops, detector,
  head) was built with it. The `TOTALSEG_FAST` switch was removed; a new project could use the faster `--fast` model.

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

v1 → v2 (twice as long) → v3 (aimed at small lesions, final). Numbers in
[model_performance_v4.md](../results/model/model_performance_v4.md),
[model_performance_v5.md](../results/model/model_performance_v5.md) and
[model_performance_v6.md](../results/model/model_performance_v6.md). Only v3's settings are kept in the config.
v3 vs v2 (head CV, 1953 training lesions): hit 84.3 → 88.9 % (+4.6, CI 3.2..6.0).
