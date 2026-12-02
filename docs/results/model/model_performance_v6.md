# Model v6 — start point v3 + lesion detector v3 (current best)

## Approach

- Detector v3 = v2 aimed at small lesions: crops with a lesion < 10 mm drawn 3× as often, half of their patches placed on the small lesion, extra per-lesion loss (0.5 × (1 − mean probability on the lesion)), best epoch picked by lesion F1 instead of voxel Dice.
- Flip TTA on the detector map, 3³ read-out. Head as before.

## Detector v3

|                       | v2 + flips  | v3 + flips  |
| --------------------- | ----------- | ----------- |
| < 10 mm marked        | 58.3 %      | 83.1 %      |
| ≥ 10 mm marked        | 85.1 %      | 90.5 %      |
| Liver / lung marked   | 76.6 / 73.4 | 91.4 / 93.5 |
| False alarms per crop | 2.6         | 7.0         |

More false alarms, but the head copes (wrong lesion 3.7 → 2.9 % on CV).

## Notes

- Remaining CV misses (217): far > 5 mm 4.4 % of lesions (mostly start > 10 mm), inside another lesion 2.9 %, near and not marked 2.5 %, near and marked 1.3 %.
- Tried on top, no gain: "stay at start" rule, constellation matching with detector blobs, baseline size / organ checks.
- Assumptions still to check: the click is at the true lesion centre, uniGradICON share_mm 40 grouping (one click = share_mm 0), mask-free fallback.
