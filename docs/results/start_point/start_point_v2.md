# Start point v2 — First approach and local registration

## Approach

- Starts from the v1 point (landmarks + host organ shift).
- Rigid registration (SimpleITK, Mattes mutual information) of an 80 mm baseline box around the lesion to a 128 mm follow-up box around the v1 point, 2 mm sampling.
- Soft tissue window [-300, 300] HU; lung lesions (host = lung lobe) use a lung window [-1000, 200] HU, because in the soft window the lung is flat air and only vessels/airways show the movement.
- Lesions + 6 mm are left out of the match (they change between scans); inside an organ only the organ + 10 mm is used.
- Safety checks: corrections > 25 mm or < 500 usable voxels → keep the v1 point. Single-threaded, so every run gives the same point.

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

- Biggest single improvement of the start point before uniGradICON; every organ gains.
- It only searches about ± 25 mm, so it cannot fix big v1 misses: lesions > 16 mm off stay > 16 mm off.
- Good starts get slightly worse (start ≤ 10 mm: 100 → ~95 % within 10 mm).
- Tried and dropped: acceptance margin growing with correction distance, multi-start (whole-body fit / organ box candidates, lowest MI wins: 80.4 → 80.3 %), lung lobe box.
- Caveat: the lesion masking uses the true baseline lesion masks, which are not available at use time. Since v3 this only matters for the fallback (0 val lesions).
