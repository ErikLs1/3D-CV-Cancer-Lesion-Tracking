# Start point v3 — v1 + uniGradICON

## Approach

- uniGradICON, a pretrained deformable registration network, lines up a 192 mm cube of the baseline scan around the
  click with a 192 mm cube of the follow-up scan around the v1 point.
- The cubes are resampled to 175³ (about 1.1 mm), and the network output is refined with 50 optimisation steps per
  pair. The click is then moved through the resulting deformation.
- During development, lesions of one scan pair that were less than 40 mm apart shared one registration, to save time.
  The cube was then centred on their mean position, so it used the positions of other lesions. The final run gives
  every validation and test lesion its own registration (training still shares).

## Results vs official registration

Validation, 182 lesions.

| Method                                   | Median error mm | Within 5 mm % | Within 10 mm % | Within 16 mm % | Within 20 mm % |
| ---------------------------------------- | --------------- | ------------- | -------------- | -------------- | -------------- |
| Official registration (`cog_propagated`) | 8.7             | 40.1          | 51.1           | 63.2           | 69.2           |
| Start point v1                           | 10.3            | –             | 47.3           | 76.4           | –              |
| Start point v2                           | 7.1             | –             | 63.7           | 78.6           | –              |
| **Start point v3**                       | 3.7             | 59.9          | 76.4           | 86.8           | 91.2           |

Train (1953 lesions): official 4.2 mm / 73.7 % / 84.1 %, v3 2.2 mm / 89.7 % / 94.7 % (median / within 10 / within 16).

Train + val, 2128 lesions, v2 → v3:

| Group              | Lesions | Median mm   | Within 10 mm % | Within 16 mm % |
| ------------------ | ------- | ----------- | -------------- | -------------- |
| All                | 2128    | 4.4 → 2.2   | 80.4 → 88.7    | 89.8 → 94.2    |
| Lung               | 666     | 2.9 → 1.2   | 85.6 → 93.8    | 91.3 → 97.3    |
| Liver              | 319     | 4.7 → 2.7   | 83.1 → 87.5    | 93.7 → 94.4    |
| Lymph node         | 596     | 4.7 → 2.5   | 82.6 → 91.4    | 92.1 → 95.5    |
| Soft tissue / skin | 306     | 7.1 → 3.9   | 65.7 → 78.4    | 80.1 → 88.6    |
| v2 start > 16 mm   | 217     | 24.5 → 13.6 | 0 → 39.6       | 0 → 58.5       |
| v2 start ≤ 10 mm   | 1710    | 3.4 → 1.8   | 100 → 96.4     | 100 → 99.1     |

Better by > 2 mm for 877 lesions, worse for 153, about the same for 1098.

## Notes

- Better than the official registration on every measure and, unlike local registration, it also fixes part of the
  far misses.
- A second pass, whole-body registration and LesionLocator gave no gain.
- The tables above use shared registrations. With one registration per lesion the result is almost the same:
  validation median 3.5 mm, 75.8% within 10 mm, 91.8% within 20 mm; test median 2.4 mm, 87.3% within 10 mm.
