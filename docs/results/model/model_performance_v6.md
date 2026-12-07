# Model v6 — start point v3 + lesion detector v3 (current best)

## Approach

- Detector v3: v2 trained to focus on small lesions (< 10 mm), with more small-lesion crops, an extra per-lesion loss
  and the best epoch picked by lesions found instead of voxel Dice.
- Everything else is the same as v5 (flip averaging, 3 × 3 × 3 read-out, same head).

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
