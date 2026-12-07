# Start point v2 — First approach and local registration

## Approach

- Refines the v1 point with a rigid registration: an 80 mm baseline box around the lesion is lined up with a 128 mm
  follow-up box around the v1 point.
- Lung lesions use a lung intensity window, so the vessels and airways that show the movement are visible.
- Lesions are left out of the match, because they change between scans.
- If the correction is larger than 25 mm, the v1 point is kept.

## Results vs official registration

Validation, 182 lesions (same lesions, main-8 / main-21).

| Method                                   | Median error mm | Within 10 mm % | Within 16 mm % |
| ---------------------------------------- | --------------- | -------------- | -------------- |
| Official registration (`cog_propagated`) | 8.7             | 51.1           | 63.2           |
| Start point v1                           | 10.3            | 47.3           | 76.4           |
| **Start point v2**                       | 7.1             | 63.7           | 78.6           |

Train (1953 lesions): official 4.2 mm / 73.7 % / 84.1 %, v2 4.2 mm / 81.7 % / 90.7 %.

Train + val, 2128 lesions, v1 → v2:

| Organ              | Lesions | Median mm  | Within 10 mm % | Within 16 mm % |
| ------------------ | ------- | ---------- | -------------- | -------------- |
| All                | 2128    | 6.6 → 4.4  | 68.8 → 80.4    | 85.5 → 89.8    |
| Lung               | 666     | 4.7 → 2.9  | 79.0 → 85.6    | 88.9 → 91.3    |
| Liver              | 319     | 7.6 → 4.7  | 66.5 → 83.1    | 90.6 → 93.7    |
| Lymph node         | 596     | 6.6 → 4.7  | 71.8 → 82.6    | 89.9 → 92.1    |
| Soft tissue / skin | 306     | 11.8 → 7.1 | 43.1 → 65.7    | 66.7 → 80.1    |

## Notes

- The biggest start point improvement before uniGradICON; every organ gains.
- It only searches about ± 25 mm, so it cannot fix far misses: lesions more than 16 mm off stay more than 16 mm off.
- Good start points get slightly worse (about 5 % of those within 10 mm are pushed out).
- No longer used: replaced by uniGradICON in v3 (see [start point analysis](../../analysis/start_point_analysis.md)).
