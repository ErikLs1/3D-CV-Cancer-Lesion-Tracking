# Model v1 — start point v1 (TotalSegmentator + landmark registration + host organ)

**Run:** main-28 (2026-11-08, `test_run_20261108_093222`)

## Approach

- Start point v1 (no local registration).
- Frozen nnFoundation encoder, template matching, fusion + distance channel, heatmap head (~81k trained parameters).
- Target: Gaussian (sigma 2 mm) × follow-up lesion mask. Follow-up window randomly shifted ± 16 mm. Scan z-score normalisation.
- Full training data: 1947 lesions / 219 patients. Early-stopped after 9 epochs, best epoch (1) picked on validation hit. ~580 s per epoch on a V100.

## Results vs official registration (validation)

| Method                     | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
|----------------------------|-----------|---------------|----------------|----------------|-------|
| Official registration      | 8.7       | 40.1          | 51.1           | 69.2           | TODO  |
| Start point v1 alone       | ~10.0     | –             | ~50            | –              | –     |
| **Start point v1 + model** | 5.7       | 47.3          | 72.0           | 87.9           | 64.3  |

Hit = predicted point inside the true follow-up lesion mask.

Hit per organ: lymph node 81.1, soft tissue 78.4, lung 69.1, liver 30.0.

## Notes

- First full-data run; beats the official registration on every distance measure.
- Liver is the weak spot (13× more liver data than the 150-lesion runs barely helped: 27.5 → 30.0).
- Val loss kept falling, hit flat at 62–64 → epoch-to-epoch differences are noise.
- Fine-tuning the encoder and cosine LR were tried on top (hit 64.8–65.9) and removed: same plateau.
