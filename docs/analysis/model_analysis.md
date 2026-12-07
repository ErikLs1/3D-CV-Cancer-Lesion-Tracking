# Model analysis

All measurements below are based on the validation lesions.

## What each part adds

The head was retrained with one part removed at a time and everything else was the same as the final model.

| Removed part              | Hit       | Median error | Within 5 mm | Verdict                                      |
| ------------------------- | --------- | ------------ | ----------- | -------------------------------------------- |
| Detector                  | **-14.3** | **+1.7 mm**  | **-16.5**   | by far the most important part               |
| Mask-weighted loss        | -3.3      | +0.5 mm      | -3.3        | clear gain: the peak lands inside the lesion |
| Random crop shift         | -1.7      | 0.0 mm       | -3.3        | small gain                                   |
| Template matching         | -1.1      | +0.4 mm      | -6.0        | small for hit, clear for precision           |
| Direct follow-up features | -0.6      | +0.1 mm      | -1.1        | within noise                                 |

## Distance channel

The head gets one extra input channel, the distance of every heatmap cell to the start point, divided by half the
crop width. It tells the model that the lesion is probably near the start point.

Two heads trained the same way, one with the channel set to zeros:

| Metric          | With distance | Without | Difference (95 % CI) |
| --------------- | ------------- | ------- | -------------------- |
| Hit %           | 84.1          | 83.0    | -1.1 (-5.4..2.7)     |
| Median error mm | 1.75          | 2.56    | +0.81 (excludes 0)   |
| CPM@5 %         | 76.4          | 69.2    | -7.1                 |
| CPM@10 %        | 86.8          | 82.4    | -4.4 (-9.1..0.0)     |

- Without the channel the point is less precise and the hit difference is within noise. Therefore the channel is kept since it improves the final point quite a lot;
- It helps when the start point is good and hurts when it is far off, where it pulls the prediction toward the wrong place. That could be fixed by a better start point.

## CT normalisation

Every crop is z-scored with the mean and standard deviation of its whole scan (`scan_zscore`). The alternative,
`nnunet_ct`, was never better apart from within 5 mm
(hit 57.1 vs 58.2 %, within 10 mm 65.4 vs 69.8 %, earlier model version). `nnunet_ct` also gave more predictions far away from the
actual lesion, so `scan_zscore` was selected.
