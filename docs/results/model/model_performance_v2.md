# Model v2 — start point v2 (First appraoch and local registration)

## Approach

- Same model and training as v1, only the start point changed to v2 (local registration).
- Encoder in float16 (epochs ~180 s instead of ~580 s, same results).

## Results vs official registration (validation)

| Method                               | Median mm | Within 5 mm % | Within 10 mm % | Within 20 mm % | Hit % |
| ------------------------------------ | --------- | ------------- | -------------- | -------------- | ----- |
| Start point v2 alone                 | 6.8       | –             | 68.7           | –              | –     |
| **Start point v2 + model (main-41)** | 4.7       | 51.1          | 77.5           | 90.1           | 67.6  |

Hit per organ: lymph node 81.1, lung 69.1, liver 42.5.

Model vs its own start point (patient bootstrap): within 10 mm +8.8 points (95 % CI 1.3..14.6).

## Notes

- v1 → v2: hit 64.3 → 67.6, median 5.7 → 4.7 mm. The gain comes from the start point (liver 30 → 42.5).
- Lung window for lung lesions: hit 65.4, median 4.5 → tie.
- The model still makes liver worse than its own start point (start within 10 mm 77.5 → model 70).
