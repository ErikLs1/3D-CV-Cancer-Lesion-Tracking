# Distance Channel Ablation Study

## Objective

The objective of this study is to investigate the
contribution of the Distance Channel to longitudinal
cancer lesion tracking and its dependency on
registration accuracy.

## Experiments

1. Inference-time Distance Channel ablation.
2. Controlled retraining with and without the
   Distance Channel.
3. Fixed Distance Channel scaling.
4. Exploratory adaptive Distance Channel scaling.
5. Registration-dependent failure analysis.

## Dataset

- Training: 1953 lesions, 218 patients.
- Validation: 182 lesions, 26 patients.
- Test: 276 lesions, 29 patients (not used).

All reported experimental results are based on
the validation set.

## Results

| Experiment | Hit rate | Median error |
|---|---:|---:|
| Provided baseline | 84.62% | 1.83 mm |
| Inference-time ablation | 54.40% | 6.8 mm |
| Retrained baseline | 84.07% | 1.75 mm |
| Retrained ablation | 82.97% | 2.56 mm |
| Fixed scaling (0.50) | 85.16% | 1.51 mm |
| Fixed scaling (0.75) | 85.16% | 1.54 mm |
| Adaptive scaling | 86.26% | 1.45 mm |

## Main findings

Removing the Distance Channel during inference
substantially reduces tracking performance.

After retraining, removing the channel has a smaller
effect on hit rate but increases localization error.

For lesions with registration errors above 20 mm,
the hit rate increased from 12.50% to 31.25%
after retraining without the Distance Channel.
However, this subgroup contains only 16 lesions.

Adaptive scaling achieved a preliminary improvement
in validation hit rate, but the improvement was
not statistically significant.

## Files

- heatmap_ablation.py: modified Heatmap Head
  with a zero-valued Distance Channel.
- heatmap_scaling.py: modified Heatmap Head
  with a distance scaling coefficient.
- evaluate_distance.py: inference-time ablation.
- evaluate_distance_scaling.py: fixed scaling.
- train_head_baseline.py: control retraining.
- train_head_ablation.py: ablation retraining.
- adaptive_analysis.py: adaptive prediction analysis.
- results/: aggregated experimental results.

## Usage

The scripts depend on the original lesion_tracking
package, pretrained weights, registration caches
and detector probability maps.

From the main repository directory, configure:

    export PYTHONPATH="$PWD:$PYTHONPATH"
    export LESION_TRACKING_PROJECT="/path/to/data"
    export FINAL_RUN="/path/to/checkpoint_directory"

For scaling comparisons, also configure:

    export BASELINE_RUN="/path/to/baseline_predictions"

Run the corresponding script using the project's
Python environment.

The adaptive analysis accepts command-line arguments.
Use --help to inspect the required input paths.

## Limitations

- Retraining was performed with a single random seed.
- Adaptive parameters were selected on the validation set.
- Adaptive scaling was evaluated using saved predictions,
  not an independently trained adaptive architecture.
- Registration subgroup results are exploratory.
- The test set remains untouched.
- Compatibility with the latest repository revision
  and exact dataset provenance require verification.
- The relocated training and evaluation scripts have
  passed syntax checks but have not been rerun end-to-end.

## Conclusion

The Distance Channel improves overall localization
accuracy, but its usefulness depends on registration
quality. Confidence-aware distance scaling may be
a promising direction for further investigation.
