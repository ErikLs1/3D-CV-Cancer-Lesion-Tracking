# Model v4 — start point v3 + lesion detector v1

## Approach

- Lesion detector v1: full nnFoundation U-Net (pretrained encoder + decoder, all trained), random 96³ patches of the follow-up crops, BCE + Dice, 20 epochs × 500 steps.
- 5 patient folds → out-of-fold detector maps for the training lesions (so the head learns how good the detector really is), full detector for validation. ~50 min on 5 V100s in parallel.
- The detector map is one extra input channel of the heatmap head. Rest as v3.

## Detector v1 (validation, threshold 0.5)

|                             | Value                                              |
| --------------------------- | -------------------------------------------------- |
| Tracked lesion marked       | 81.8 % (≥ 10 mm 91.2, < 10 mm 69.6)                |
| Per organ marked            | liver 77.5, lung 67.3, lymph 91.9, soft tissue 100 |
| False alarms per 96 mm crop | 3.8                                                |

## Results vs official registration (validation, 182 lesions)

| Method                 | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| ---------------------- | --------- | ------------- | -------------- | -------------- | ----- |
| Official registration  | 8.7       | 40.1          | 51.1           | 69.2           | TODO  |
| Start point v3 alone   | 3.7       | 59.9          | 76.4           | 91.2           | –     |
| Model v3 (no detector) | 3.4       | 64.8          | 79.7           | 92.9           | 70.3  |
| **Model v4**           | 2.2       | 71.4          | 83.5           | –              | 80.2  |

Paired vs v3 (same lesions, patient bootstrap): hit +9.9 (95 % CI 2.2..18.6), 21 lesions only v4 hits vs 3 only v3.

Hit per organ (v3 → v4): liver 42.5 → 70.0, lymph node 89.2 → 97.3, others 28.6 → 85.7, lung 76.4 → 76.4, soft tissue 75.7 → 75.7.

## Notes

- Biggest model-side gain so far, mostly liver.
- Start ≤ 10 mm: hit ~85 → 92.8. Start > 10 mm: 23.3 → 39.5.
- Lung unchanged: detector lung recall only 67 %.
- Wrong lesion (point inside another lesion): 4.9 %.
