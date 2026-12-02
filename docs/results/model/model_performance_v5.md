# Model v5 — start point v3 + lesion detector v2

## Approach

- Detector v2 = detector v1 trained twice as long (40 epochs). Rest as v4.
- main-33 adds two cheap changes: detector map averaged over 8 mirrored inputs (flip TTA), and the final point read out from the 3³ cells around the peak instead of 7³.
- First model with 5-fold patient cross-validation of the head (OOF on 1953 train lesions) as the main decision measure, because one val run cannot see changes < ~6 points.

## Detector v2 (validation, threshold 0.5)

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
| Official registration     | 8.7       | 51.1           | TODO  |
| Start point v3 alone      | 3.7       | 76.4           | –     |
| Model v4                  | 2.2       | 83.5           | 80.2  |
| **Model v5**              | 2.1       | 83.0           | 81.3  |
| **Model v5 + flips + 3³** | –         | –              | 83.0  |

Cross-validation (OOF, 1953 train lesions): hit 82.4 → 84.3 (flips + 3³).

## Notes

- v4 → v5 on val: +1.1 hit (CI -2.6..5.9) = noise.
- 3³ read-out: +1.4 hit on CV for free. Snapping to detector blobs and heatmap × detector map: no gain.
- Remaining near misses are mostly small lesions the detector does not mark → detector v3.
