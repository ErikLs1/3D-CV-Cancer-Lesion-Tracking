# Model v3 — start point v3 (uniGradICON)

## Approach

- Same model and training as v2, follow-up crop now centred on the uniGradICON point (start point v3).
- Full data, best epoch 5 (early stop at 13), picked on validation.
- This is the baseline the detector versions are compared against (paired comparisons).

## Results vs official registration (validation, 182 lesions / 26 patients)

| Method                     | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| -------------------------- | --------- | ------------- | -------------- | -------------- | ----- |
| Official registration      | 8.7       | 40.1          | 51.1           | 69.2           | TODO  |
| Start point v3 alone       | 3.7       | 59.9          | 76.4           | 91.2           | –     |
| **Start point v3 + model** | 3.4       | 64.8          | 79.7           | 92.9           | 70.3  |

Locked test set (276 lesions / 29 patients): hit 71.0 (74.3 with the later 3³ read-out).

## Notes

- Better start point, but the model now adds only +3.3 points within 10 mm over it (CI -0.8..7.4); before it was +8.8.
- Start ≤ 10 mm: hit ~85 %. Start > 10 mm (43 lesions): hit 23.3 %, within 10 mm 18.6 % → far misses must be fixed by the start point.
- Liver: model worse than its start point (median 5.7 → 6.3 mm).
- Tried on top, no gain: bigger decoder head (hit 70.0), random far start noise in training (67.6), LesionLocator masks (no gain).
- Oracle test: giving the head the TRUE follow-up lesion masks → hit 94.5 %. Finding where lesions are is the bottleneck, not the matching → led to the lesion detector (v4).
