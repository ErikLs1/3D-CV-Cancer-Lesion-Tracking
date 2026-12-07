# Model v4 — start point v3 + lesion detector v1

## Approach

- Lesion detector v1: the full nnFoundation U-Net (pretrained encoder and decoder) trained to mark lesions.
- For each training lesion, the detector map comes from a detector that never saw that patient (5 patient folds), so
  the head learns how reliable the detector is on new scans.
- The detector map is one extra input channel of the heatmap head. Everything else is the same as v3.

## Detector v1

|                             | Value                                              |
| --------------------------- | -------------------------------------------------- |
| Tracked lesion marked       | 81.8 % (≥ 10 mm 91.2, < 10 mm 69.6)                |
| Per organ marked            | liver 77.5, lung 67.3, lymph 91.9, soft tissue 100 |
| False alarms per 96 mm crop | 3.8                                                |

## Results vs official registration

| Method                  | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| ----------------------- | --------- | ------------- | -------------- | -------------- | ----- |
| Start point v3 alone    | 3.7       | 59.9          | 76.4           | 91.2           | –     |
| Model without detector  | 3.4       | 64.8          | 79.7           | 92.9           | 70.3  |
| **Model with detector** | 2.2       | 71.4          | 83.5           | –              | 80.2  |

Hit per organ (v3 → v4): liver 42.5 → 70.0, lymph node 89.2 → 97.3, others 28.6 → 85.7, lung 76.4 → 76.4, soft tissue 75.7 → 75.7.

## Notes

- Biggest gain of the model so far: hit 70.3 → 80.2 %, mostly from liver (42.5 → 70.0 %).
- It helps both close and far start points: hit about 85 → 92.8 % for start points within 10 mm, 23.3 → 39.5 % for
  the rest.
- Lung did not improve, because the detector marks only 67 % of lung lesions.
- In 4.9 % of lesions the point lands inside a different lesion.
