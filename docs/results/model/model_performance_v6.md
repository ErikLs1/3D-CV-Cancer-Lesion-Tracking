# Model v6 — start point v3 + lesion detector v3 (current best)

**Run:** main-34 (2026-11-23, `test_run_20261123_164118`), CV: `runs/head_cv_v3_tta`

## Approach

- Detector v3 = v2 aimed at small lesions: crops with a lesion < 10 mm drawn 3× as often, half of their patches placed on the small lesion, extra per-lesion loss (0.5 × (1 − mean probability on the lesion)), best epoch picked by lesion F1 instead of voxel Dice.
- Flip TTA on the detector map, 3³ read-out. Head as before.

## Detector v3 (out-of-fold on 1953 train lesions, threshold 0.5)

|                       | v2 + flips  | v3 + flips  |
|-----------------------|-------------|-------------|
| < 10 mm marked        | 58.3 %      | 83.1 %      |
| ≥ 10 mm marked        | 85.1 %      | 90.5 %      |
| Liver / lung marked   | 76.6 / 73.4 | 91.4 / 93.5 |
| False alarms per crop | 2.6         | 7.0         |

More false alarms, but the head copes (wrong lesion 3.7 → 2.9 % on CV).

## Results vs official registration

Validation (182 lesions / 26 patients):

| Method                 | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
|------------------------|-----------|---------------|----------------|----------------|-------|
| Official registration  | 8.7       | 40.1          | 51.1           | 69.2           | TODO  |
| Start point v3 alone   | 3.7       | 59.9          | 76.4           | 91.2           | –     |
| Model v3 (no detector) | 3.4       | 64.8          | 79.7           | 92.9           | 70.3  |
| **Model v6**           | 1.8       | 77.5          | 86.8           | 92.9           | 84.6  |

Model vs its own start point (patient bootstrap): within 10 mm +10.4 points (CI 3.4..17.5), median −1.8 mm (CI 0.6..2.8).

Within 10 mm per organ (start → model): liver 67.5 → 92.5, lung 76.4 → 90.9, soft tissue 67.6 → 70.3, lymph node 91.9 → 89.2.

| Measure        | Val  | CV (OOF, 1953) | Test (276 / 29 patients) |
|----------------|------|----------------|--------------------------|
| Hit %          | 84.6 | 88.9           | 81.9                     |
| Median mm      | 1.8  | –              | 1.3                      |
| Within 10 mm % | 86.8 | –              | 88.8                     |

- CV vs v5 + flips: +4.6 hit (CI 3.2..6.0; 122 lesions gained, 33 lost).
- Test vs model v3: +7.6 hit (CI 2.8..13.1). Test hit per organ: lung 90.3, lymph node 87.5, liver 83.3, others 50.0.
- Start ≤ 10 mm: hit 94.2 % (val). Start > 10 mm: 53.5 % (val).

## Notes

- Current best model. The test set has now been looked at twice (v5 and v6), so no further choices are made from it.
- On test, within 10 mm is the same as the start point (88.8): the gain there is precision inside the lesion, not reach.
- Remaining CV misses (217): far > 5 mm 4.4 % of lesions (mostly start > 10 mm), inside another lesion 2.9 %, near and not marked 2.5 %, near and marked 1.3 %.
- Tried on top, no gain: "stay at start" rule, constellation matching with detector blobs, baseline size / organ checks.
- Assumptions still to check: the click is at the true lesion centre, uniGradICON share_mm 40 grouping (one click = share_mm 0), mask-free fallback.
