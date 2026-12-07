# Start point v1 — TotalSegmentator, Landmark registration and Host organ shift

## Approach

- TotalSegmentator finds the organs in both scans, and their centres are used as landmarks.
- A lesion inside an organ (spleen, kidneys, liver, pancreas, adrenals, lung lobes) moves as much as that organ's
  centre. Other lesions are moved by one transform fitted to all landmarks (whole-body fit).

## Results vs official registration

Validation, 182 lesions.

| Method                | Median error mm | Within 10 mm % | Within 16 mm % |
| --------------------- | --------------- | -------------- | -------------- |
| Official registration | 8.7             | 51.1           | 63.2           |
| **Start point v1**    | 10.3            | 47.3           | 76.4           |

Train + val, 2128 lesions (official registration is only listed for the 1953 train lesions: median 4.2, within 10 mm 73.7 %, within 16 mm 84.1 %):

| Organ              | Lesions | Median mm | Within 10 mm % | Within 16 mm % |
| ------------------ | ------- | --------- | -------------- | -------------- |
| All                | 2128    | 6.6       | 68.8           | 85.5           |
| Lung               | 666     | 4.7       | 79.0           | 88.9           |
| Liver              | 319     | 7.6       | 66.5           | 90.6           |
| Lymph node         | 596     | 6.6       | 71.8           | 89.9           |
| Soft tissue / skin | 306     | 11.8      | 43.1           | 66.7           |

## Notes

- Using the host organ instead of only the whole-body fit helps most for liver (median 19.4 → 11.3 mm, earlier code).
- Compared with the official registration, v1 is less precise close to the lesion but has fewer far misses.
- Soft tissue lesions are the weakest, because they have no host organ.
