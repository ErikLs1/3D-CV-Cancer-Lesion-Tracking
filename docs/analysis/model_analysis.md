# Model analysis

## Component ablation: what each part adds (2026-12-06)

### Setup

A teammate retrained the head with one part removed at a time and scored it on the 182 validation lesions
(26 patients). Everything else was the same as the final model: 1953 training lesions, detector v3 maps, 3³ read-out.
The random crop shift is compared with its own control run, because without the shift 2 training lesions have no
valid window (1951 lesions). One seed, no confidence intervals.

| Model                                 | Hit %    | Median mm | Mean mm | CPM@5 %  | CPM@10 % | CPM@20 % |
| ------------------------------------- | -------- | --------- | ------- | -------- | -------- | -------- |
| **Full model**                        | **85.2** | **1.7**   | **5.6** | **78.0** | **86.8** | **92.3** |
| Without detector                      | 70.9     | 3.4       | 7.3     | 61.5     | 78.6     | 91.8     |
| Without template matching             | 84.1     | 2.1       | 6.1     | 72.0     | 85.7     | 91.2     |
| Without mask-weighted loss            | 81.9     | 2.2       | 6.1     | 74.7     | 85.2     | 92.3     |
| Without direct follow-up features     | 84.6     | 1.8       | 5.9     | 76.9     | 86.3     | 92.3     |
| **Shift control** (1951 lesions)      | **85.2** | **1.8**   | **5.7** | **77.5** | **86.8** | **92.3** |
| Without random crop shift (1951)      | 83.5     | 1.8       | 5.9     | 74.2     | 85.7     | 92.3     |

What was removed:

- **Detector** - no detector map as input (`lesion_map` off).
- **Template matching** - no similarity maps; the head sees only the follow-up features, the distance and the detector map.
- **Mask-weighted loss** - plain Gaussian target (`mask_weight` 0) instead of the Gaussian cut to the lesion mask.
- **Direct follow-up features** - the head sees the similarity maps but not the follow-up features themselves.
- **Random crop shift** - the training window is always centred on the start point (`max_shift_mm` 0).

### What it shows

| Part removed              | Hit      | CPM@5    | Verdict                                       |
| ------------------------- | -------- | -------- | --------------------------------------------- |
| Detector                  | -14.3    | -16.5    | by far the most important part                |
| Mask-weighted loss        | -3.3     | -3.3     | clear gain: the peak lands inside the lesion  |
| Random crop shift         | -1.7     | -3.3     | small gain                                    |
| Template matching         | -1.1     | -6.0     | small for hit, clear for precision            |
| Direct follow-up features | -0.6     | -1.1     | within noise                                  |

- 1 lesion is 0.55 points. Differences of 1-2 points (2-3 lesions) can come from training noise alone: the final
  model (84.6) and this baseline (85.2) differ by 0.6 points with the same setup.
- CPM@20 hardly moves (91.2-92.3) for any part. The lesions more than 20 mm off are far misses of the start point,
  and no part of the head fixes them.
- The distance channel was tested the same way earlier (next section): without it, median +0.8 mm and CPM@10 -4.4.

## Distance channel: kept, removing it makes the model worse (2026-11-28)

### What it is

The heatmap head gets one extra input channel: the distance of every heatmap cell to the start point (uniGradICON),
divided by half the crop width (`model/fusion.py`, `distance_channel`). It is a prior: "the lesion is probably near the
start point". The question was whether the model needs it, or whether it only pulls predictions toward a wrong start.

### Setup

The experiments were done by a teammate. They used the 182 validation lesions (26 patients) and the final model setup
(detector v3 maps, 3³ read-out). The locked test set was not used. For the retraining test, two heads were trained the
same way: 1953 training lesions, the same out-of-fold detector maps, 10 epochs, seed 0. The only difference is that one
of them gets a distance channel of zeros. Paired patient bootstrap, B vs A.

### 1. Turning it off in the trained model: it collapses

| Distance channel at inference | Hit % | Median mm | CPM@10 % | Wrong lesion % |
| ----------------------------- | ----- | --------- | -------- | -------------- |
| As trained (final model)      | 84.6  | 1.8       | 86.8     | 3.8            |
| Zero                          | 54.4  | 6.8       | 52.7     | 19.8           |
| × 0.25                        | 80.8  | 1.8       | 79.7     | 7.7            |
| × 0.50                        | 85.2  | 1.5       | 83.0     | 4.9            |
| × 0.75                        | 85.2  | 1.5       | 86.3     | 3.3            |

Hit -30.2 points (CI -38.0..-20.8). This only shows that the trained head relies on the channel heavily. It does not
show whether a head trained without it would be worse. The retraining test answers that.

### 2. Retrained without it: worse

| Metric          | With distance | Without (zeros) | Difference (95 % CI)  |
| --------------- | ------------- | --------------- | --------------------- |
| Hit %           | 84.1          | 83.0            | -1.1 (-5.4..2.7)      |
| Median error mm | 1.75          | 2.56            | +0.81 (CI excludes 0) |
| CPM@5 %         | 76.4          | 69.2            | -7.1                  |
| CPM@10 %        | 86.8          | 82.4            | -4.4 (-9.1..0.0)      |
| CPM@20 %        | 92.9          | 89.6            | -3.3                  |
| Wrong lesion %  | 3.8           | 4.9             | +1.1                  |

- Without the channel the prediction is less precise. The median error is 0.8 mm larger (CI excludes 0), CPM@5 drops
  by 7 points, and CPM@10 drops by 4.4 points (CI borderline at 0).
- The hit difference (-1.1) is within noise.
- **Decision: keep the distance channel.**

### 3. Where it helps and where it hurts

Hit % by the start point's true error (retrained heads):

| Start error | Lesions | With distance | Without | Difference |
| ----------- | ------- | ------------- | ------- | ---------- |
| ≤ 5 mm      | 109     | 95.4          | 92.7    | -2.8       |
| 5–10 mm     | 30      | 86.7          | 76.7    | -10.0      |
| 10–20 mm    | 27      | 77.8          | 81.5    | +3.7       |
| > 20 mm     | 16      | 12.5          | 31.3    | +18.8      |

- When the start point is good (≤ 10 mm, 139 of 182 val lesions), the prior helps. When it is far off (> 20 mm), the
  prior pulls the prediction toward the wrong place.
- The true start error is not known at use time, so this split cannot be used directly. Per organ the hit was the same
  or slightly lower without the channel, and the median error was higher in every organ except skeleton.
- This matches an earlier test (main-19, start noise during training). Making the head trust the start point less made
  far starts worse, not better: the head cannot find lesions far from the start point by itself, so far misses have to
  be fixed by the start point.

### 4. Scaling it down when uniGradICON moved the point a lot: not adopted

- A large uniGradICON correction (> 10 mm, 83 val lesions) is a weak sign of a bad start (Spearman rho 0.37 between the
  shift and the start error). Scaling the channel by 0.75, or by 0.50 for those lesions, gave hit 86.3 vs 84.6:
  +1.65 (CI -1.5..4.9), but CPM@10 went down by 1.65.
- The threshold and scales were picked on validation and never checked on other lesions, so this is not a result.

### Limits

- One training seed and 26 validation patients. The retrained baseline (84.1) and the final model (84.6) differ by
  0.5 points from training noise alone.
- The subgroup tables use the true start error, which the model does not have. They explain the mechanism, not a rule
  that can be used.

## CT normalisation: scan z-score only (nnunet_ct removed 2026-11-30)

Every crop is z-scored with the mean and standard deviation of its whole scan (`scan_zscore`; the two numbers are saved
with the crop). The alternative, `nnunet_ct`, clipped to the 0.5 / 99.5 % HU percentiles of the training lesions and
z-scored with their mean and std (an "intensity fingerprint" computed from the training crops).

main-24 (2026-11-07) compared them with everything else the same (150 training lesions, the main-20 setup):

| Validation     | scan_zscore (main-20) | nnunet_ct (main-24) |
| -------------- | --------------------- | ------------------- |
| Hit %          | 58.2                  | 57.1                |
| Within 5 mm %  | 41.8                  | 45.1                |
| Within 10 mm % | 69.8                  | 65.4                |
| Within 20 mm % | 88.5                  | 85.2                |
| Liver hit %    | 32.5                  | 30.0                |

- `nnunet_ct` was never better, apart from within 5 mm. It also didn't help liver, where the model was weakest, so the
  liver problem was not about intensity scaling.
- `scan_zscore` needs nothing from the training set, so the same crop gives the same input in every run and at use time.
- The final model was trained with `scan_zscore`, so removing the other option and the fingerprint code changes no
  result.
