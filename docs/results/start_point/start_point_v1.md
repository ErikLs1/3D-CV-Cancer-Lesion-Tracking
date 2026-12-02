# Start point v1 — TotalSegmentator, Landmark registration and Host organ shift

## Approach

- TotalSegmentator organ masks in both scans.
- Organ centres are the landmarks.
- A lesion inside an organ (spleen, kidneys, liver, pancreas, adrenals, lung lobes) moves as much as that organ's centre. All other lesions keep the whole-body fit.
- No CT matching around the lesion yet.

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

- Host organ vs whole-body fit only (earlier measurement, older code): within 16 mm 65.9 → 78.6 %, liver median 19.4 → 11.3 mm. The gain is mostly liver.
- v1 is worse than the official registration close to the lesion (median, within 10 mm) but has fewer large misses (within 16 mm).
- Soft tissue lesions are the weakest: they have no host organ, so they only get the whole-body fit.
