# Model v1 — start point v1 (TotalSegmentator + landmark registration + host organ)

## Approach

- Start point v1.
- Frozen nnFoundation encoder, template matching, fusion, distance channel and heatmap head.
- Target: Gaussian (sigma 2 mm) × follow-up lesion mask. Follow-up window randomly shifted ± 16 mm. Scan z-score normalisation.

## Results vs official registration (validation)

| Method                     | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| -------------------------- | --------- | ------------- | -------------- | -------------- | ----- |
| Start point v1 alone       | ~10.0     | –             | ~50            | –              | –     |
| **Start point v1 + model** | 5.7       | 47.3          | 72.0           | 87.9           | 64.3  |

Hit is predicted point inside the true follow-up lesion mask.

Hit per organ: lymph node 81.1, soft tissue 78.4, lung 69.1, liver 30.0.

## Notes

- First full-data run; beats the official registration on every distance measure.
- Liver is the weak spot. Training model only on liver showed that adding more data does not solve the problem.
- Val loss kept falling, hit flat at 62–64.
- Fine-tuning the encoder and cosine LR were tried on top but no gain was seen.
