# Model v5 — start point v3 + lesion detector v2

## Approach

- Detector v2: detector v1 trained twice as long (40 epochs).
- Detector map averaged over flipped scans, and the point read out from a 3 × 3 × 3 window instead of 7 × 7 × 7.
- From here on, decisions use 5-fold cross-validation, because one val run cannot show changes smaller than ~6 %.

## Detector v2 (validation)

|                       | v1          | v2                   |
| --------------------- | ----------- | -------------------- |
| Tracked lesion marked | 81.8 %      | 84.5 %               |
| < 10 mm marked        | 69.6 %      | 78.5 %               |
| Liver / lung marked   | 77.5 / 67.3 | 92.5 / 78.2          |
| False alarms per crop | 3.8         | 3.2 (2.5 with flips) |

## Results vs official registration

Validation (182 lesions):

| Method                    | Median mm | Within 10 mm % | Hit % |
| ------------------------- | --------- | -------------- | ----- |
| Start point v3 alone      | 3.7       | 76.4           | –     |
| Model v4                  | 2.2       | 83.5           | 80.2  |
| **Model v5**              | 2.1       | 83.0           | 81.3  |
| **Model v5 + flips + 3³** | –         | –              | 83.0  |

## Notes

- v5 beats v4 by 1.1 % hit on val, but this is within noise (CI -2.6 to 5.9).
- The 3 × 3 × 3 read-out adds 1.4 % hit for free. Other read-out tweaks gave nothing.
- Most remaining near misses are small lesions the detector misses, which led to detector v3.
