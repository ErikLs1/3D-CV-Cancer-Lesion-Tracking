# Start point v3 — v1 + uniGradICON

## Approach

- uniGradICON: pretrained deformable registration network (https://github.com/uncbiag/uniGradICON), not trained by us.
- Baseline: 192 mm cube centred on the click. Follow-up: 192 mm cube centred on the v1 point (landmarks + host organ, **not** the v2 point). Resampled to 175³ (~1.1 mm), HU window [-1000, 1000].
- Network + 50 steps of instance optimisation, then the click is moved through the deformation field.
- Lesions of one scan pair within 40 mm share one registration (speed). ~17 s per lesion on 5 V100s, ~10 h for all lesions.
- If uniGradICON fails, the v1 point is used: 4 of 2417 lesions (train 2 / 1959, val 0 / 182, test 2 / 276). Until 2026-11-30 the v2 point was used there; v2 was then removed ([analysis](../../analysis/start_point_analysis.md)).

## Results vs official registration

Validation, 182 lesions (same lesions, main-8 / main-21 / main-34).

| Method | Median error mm | Within 5 mm % | Within 10 mm % | Within 16 mm % | Within 20 mm % |
|---|---|---|---|---|---|
| Official registration (`cog_propagated`) | 8.7 | 40.1 | 51.1 | 63.2 | 69.2 |
| Start point v1 | 10.3 | – | 47.3 | 76.4 | – |
| Start point v2 | 7.1 | – | 63.7 | 78.6 | – |
| **Start point v3** | 3.7 | 59.9 | 76.4 | 86.8 | 91.2 |

Train (1953 lesions): official 4.2 mm / 73.7 % / 84.1 %, v3 2.2 mm / 89.7 % / 94.7 % (median / within 10 / within 16).

Train + val, 2128 lesions, v2 → v3:

| Group | Lesions | Median mm | Within 10 mm % | Within 16 mm % |
|---|---|---|---|---|
| All | 2128 | 4.4 → 2.2 | 80.4 → 88.7 | 89.8 → 94.2 |
| Lung | 666 | 2.9 → 1.2 | 85.6 → 93.8 | 91.3 → 97.3 |
| Liver | 319 | 4.7 → 2.7 | 83.1 → 87.5 | 93.7 → 94.4 |
| Lymph node | 596 | 4.7 → 2.5 | 82.6 → 91.4 | 92.1 → 95.5 |
| Soft tissue / skin | 306 | 7.1 → 3.9 | 65.7 → 78.4 | 80.1 → 88.6 |
| v2 start > 16 mm | 217 | 24.5 → 13.6 | 0 → 39.6 | 0 → 58.5 |
| v2 start ≤ 10 mm | 1710 | 3.4 → 1.8 | 100 → 96.4 | 100 → 99.1 |

Better by > 2 mm for 877 lesions, worse for 153, about the same for 1098.

## Notes

- Current start point of the model. Better than the official registration on every measure.
- Unlike local registration it also fixes part of the big misses (> 16 mm group).
- Tried and dropped: second uniGradICON pass centred on the first result (val within 10 mm 76.4 → 72.5), whole-scan uniGradICON (val 66.5), LesionLocator as start / snap target (no gain).
- Still > 10 mm off: 24 % of val lesions (43), but only 11 % of test lesions. These are the main source of model misses.
- Caveat (not measured yet): with share_mm 40 the cube is centred on the mean of nearby baseline lesions, which uses other lesions' positions. A real one-click run needs share_mm 0.
