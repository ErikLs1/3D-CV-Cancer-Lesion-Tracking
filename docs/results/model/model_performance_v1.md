# Model v1 — start point v1 (TotalSegmentator + landmark registration + host organ)

## Approach

- Start point v1.
- Frozen nnFoundation encoder, template matching, fusion, distance channel and heatmap head.
- Training target: a Gaussian around the lesion centre (sigma 2 mm), kept only inside the follow-up lesion mask.
- The follow-up window is randomly shifted by up to ± 16 mm, and each scan is z-score normalised.

## Results vs official registration (validation)

| Method                     | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| -------------------------- | --------- | ------------- | -------------- | -------------- | ----- |
| Start point v1 alone       | ~10.0     | –             | ~50            | –              | –     |
| **Start point v1 + model** | 5.7       | 47.3          | 72.0           | 87.9           | 64.3  |

Hit is predicted point inside the true follow-up lesion mask.

Hit per organ: lymph node 81.1, soft tissue 78.4, lung 69.1, liver 30.0.

## Notes

- First full-data run; beats the official registration on every distance measure.
- Liver is the weak spot. A model trained only on liver was no better, so more liver data alone does not fix it.
- Val loss kept falling while hit stayed at 62–64 %, so a lower loss did not mean better points.
- Fine-tuning the encoder and a cosine learning rate schedule gave no gain.
