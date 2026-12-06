# Model Component Ablation Study

Date: 5 December 2026

## 1. Objective

The objective of this study was to investigate the
contribution of individual components of the current
longitudinal cancer lesion tracking model and determine
whether any components could be removed without
compromising localization performance.

Five components were investigated:

- Lesion detector map
- Baseline-to-follow-up template matching
- Mask-weighted heatmap loss
- Direct follow-up encoder features
- Random crop shift augmentation

The distance channel was investigated separately in
the previous distance channel ablation study.

## 2. Experimental methodology

Seven heatmap heads were trained, including two
control models and five ablation variants.

The nnFoundation encoder remained frozen.
The same model architecture, training configuration,
validation samples and checkpoint selection procedure
were used, except for the component being investigated.

Training configuration:

- Training lesions: 1953
- Validation lesions: 182
- Validation patients: 26
- Training seed: 0
- Maximum epochs: 10
- Batch size: 4
- Learning rate: 0.001
- Weight decay: 0.0001
- Dropout: 0.1
- Early stopping patience: 8
- Gaussian target sigma: 2 mm

All seven training jobs completed successfully.

### Ablation definitions

- No detector: detector maps were replaced with zeros.
- No template: template similarity maps were replaced
  with zeros.
- No mask loss: mask weight was set to zero.
- No FU features: direct follow-up features were
  replaced with zeros after template matching.
- No shift: maximum random crop shift was set to zero.

For the crop shift experiment, two training lesions
without valid centered windows were excluded from
both the control and ablation variants. Therefore,
both models used the same 1951 training lesions.

The test set was not used in this study.

## 3. Overall validation results

| Model | Hit % | Median mm | Mean mm | CPM@5 | CPM@10 | CPM@20 | Wrong lesion % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 85.2 | 1.7 | 5.6 | 78.0 | 86.8 | 92.3 | 4.4 |
| No detector | 70.9 | 3.4 | 7.3 | 61.5 | 78.6 | 91.8 | 2.2 |
| No template | 84.1 | 2.1 | 6.1 | 72.0 | 85.7 | 91.2 | 2.7 |
| No mask loss | 81.9 | 2.2 | 6.1 | 74.7 | 85.2 | 92.3 | 3.3 |
| No FU features | 84.6 | 1.8 | 5.9 | 76.9 | 86.3 | 92.3 | 4.9 |
| Shift control | 85.2 | 1.8 | 5.7 | 77.5 | 86.8 | 92.3 | 3.8 |
| No shift | 83.5 | 1.8 | 5.9 | 74.2 | 85.7 | 92.3 | 3.8 |

The retrained baseline achieved a hit rate of 85.16%,
compared with 84.62% for the original final model.

All validation lesion identifiers, organ labels and
registration errors were verified to match across
the seven experiments.

## 4. Statistical analysis

A paired patient-level bootstrap with 10,000
iterations was performed.

Patients were sampled with replacement, retaining
all lesions belonging to each sampled patient.
Identical bootstrap samples were used for the
control and ablation predictions.

Percentile-based 95% confidence intervals were
calculated for differences in performance.

All differences are defined as ablation minus control.
Negative differences in hit rate and CPM indicate
worse performance. Positive differences in localization
error also indicate worse performance.

### Hit rate differences

| Variant | Delta (pp) | 95% CI |
|---|---:|---|
| No detector | -14.286 | [-24.022, -5.303] |
| No template | -1.099 | [-5.233, 3.271] |
| No mask loss | -3.297 | [-8.242, 1.379] |
| No FU features | -0.549 | [-2.062, 0.000] |
| No shift | -1.648 | [-3.448, 0.000] |

### Effects with nominal confidence intervals excluding zero

| Variant | Metric | Delta | 95% CI |
|---|---|---:|---|
| No detector | Hit (pp) | -14.286 | [-24.022, -5.303] |
| No detector | CPM@5 (pp) | -16.484 | [-23.013, -10.078] |
| No detector | CPM@10 (pp) | -8.242 | [-13.684, -2.703] |
| No detector | Median error (mm) | +1.740 | [0.821, 2.861] |
| No detector | Mean error (mm) | +1.650 | [0.579, 2.659] |
| No template | CPM@5 (pp) | -6.044 | [-9.497, -2.256] |
| No template | Median error (mm) | +0.450 | [0.054, 0.879] |
| No mask loss | Median error (mm) | +0.491 | [0.092, 0.906] |
| No FU features | Mean error (mm) | +0.235 | [0.083, 0.388] |
| No shift | CPM@5 (pp) | -3.297 | [-5.660, -0.637] |

These intervals are exploratory and have not been
adjusted for multiple comparisons.

## 5. Hit transitions

| Variant | Both hit | Gained | Lost | Both missed |
|---|---:|---:|---:|---:|
| No detector | 127 | 2 | 28 | 25 |
| No template | 149 | 4 | 6 | 23 |
| No mask loss | 147 | 2 | 8 | 25 |
| No FU features | 154 | 0 | 1 | 27 |
| No shift | 151 | 1 | 4 | 26 |

Gained lesions were missed by the control model
but successfully localized by the ablation model.
Lost lesions represent the opposite transition.

## 6. Registration error subgroup analysis

The validation lesions were divided into four groups
according to the initial registration error.

The table reports hit rate differences in percentage
points relative to the corresponding control model.

| Variant | <=5 mm | 5-10 mm | 10-20 mm | >20 mm |
|---|---:|---:|---:|---:|
| Number of lesions | 109 | 30 | 27 | 16 |
| Number of patients | 26 | 14 | 10 | 5 |
| No detector | -4.59 | -13.33 | -55.56 | -12.50 |
| No template | 0.00 | +10.00 | -7.41 | -18.75 |
| No mask loss | -0.92 | +6.67 | -18.52 | -12.50 |
| No FU features | 0.00 | -3.33 | 0.00 | 0.00 |
| No shift | -1.83 | -3.33 | 0.00 | 0.00 |

The detector map was particularly important when
the initial registration error was between 10 and
20 mm. Removing it reduced the hit rate from
77.78% to 22.22%.

Template matching and mask-weighted loss also
appeared beneficial in cases with inaccurate
initial registration.

Removing direct FU features produced almost
identical hit rates across registration subgroups.

These subgroup findings are descriptive and should
not be interpreted as statistically established
differences between subgroups.

## 7. Organ subgroup analysis

Hit rate differences in percentage points:

| Variant | Liver | Lung | Lymph node | Soft tissue / Skin |
|---|---:|---:|---:|---:|
| Number of lesions | 40 | 55 | 37 | 37 |
| No detector | -35.00 | -12.73 | +2.70 | -5.41 |
| No template | 0.00 | -7.27 | +5.41 | 0.00 |
| No mask loss | -5.00 | -10.91 | +5.41 | 0.00 |
| No FU features | 0.00 | 0.00 | -2.70 | 0.00 |
| No shift | -2.50 | 0.00 | -2.70 | 0.00 |

The detector map showed a particularly large
contribution to liver lesion localization.

Template matching and mask-weighted loss appeared
beneficial for lung lesions.

Some ablations improved hit rates for lymph nodes.
However, the limited number of patients and the
exploratory nature of this analysis do not support
organ-specific architectural changes at this stage.

Full subgroup results are available in
subgroup_analysis.csv.

## 8. Computational considerations

| Model | Training job duration |
|---|---|
| Baseline | 6 min 54 sec |
| No detector | 6 min 51 sec |
| No template | 3 min 39 sec |
| No mask loss | 6 min 56 sec |
| No FU features | 6 min 57 sec |
| Shift control | 6 min 40 sec |
| No shift | 6 min 41 sec |

Removing template matching reduced the observed
training time per epoch from approximately 40
seconds to 22 seconds because baseline feature
extraction and template similarity computation
were skipped.

The no-template experiment also stopped after
nine epochs due to early stopping.

These measurements describe training job duration,
not independently benchmarked inference latency.

## 9. Component-specific recommendations

### Detector map: retain

The detector map had the largest observed effect.
Its removal substantially reduced hit rate and
localization accuracy, particularly when the
initial registration was inaccurate.

### Template matching: retain

Although the overall hit rate reduction was small,
removing template matching reduced CPM@5 and
increased median localization error.

The subgroup analysis also suggests a contribution
in cases with poor initial registration.

Removing template matching offers a computational
advantage, but the observed localization degradation
does not support removing it from the final model.

### Mask-weighted loss: retain

Removing mask weighting increased median localization
error by approximately 0.49 mm.

Since this component is used during training and
does not introduce additional inference computation,
retaining it is recommended.

### Direct follow-up features: retain for now

Removing direct FU features produced the smallest
observed overall hit rate reduction.

Nevertheless, mean localization error increased
by approximately 0.24 mm.

The results suggest that direct FU features may
contain partially redundant information, making
them a possible candidate for future simplification.

However, non-inferiority has not been established.
Moreover, the FU encoder remains necessary for
template matching, and the zero-input ablation
does not directly measure the efficiency of a
structurally simplified architecture.

### Random crop shift: retain

Removing random crop shift reduced CPM@5 by
approximately 3.30 percentage points.

The augmentation introduced no substantial observed
training-time overhead in this experiment.

Retaining the current augmentation is recommended.

## 10. Limitations

- Only one training seed was used.
- The validation set contained 182 lesions from
  26 patients.
- The validation set was used for checkpoint
  selection as well as ablation evaluation.
- Bootstrap intervals quantify patient sampling
  variability conditional on the trained models,
  not variability across training runs.
- Confidence intervals were not adjusted for
  multiple comparisons.
- Some organ and registration subgroups contained
  very few patients.
- Subgroup analyses were descriptive.
- Components were investigated individually;
  interactions between simultaneous removals
  were not evaluated.
- Zero-input ablations preserve the original head
  architecture and parameter count.
- Non-inferiority margins were not predefined.
- Training duration was measured from individual
  jobs rather than repeated controlled benchmarks.
- Cached crops and detector maps were reused.
- The test set was not evaluated.

## 11. Conclusion

The ablation study provides evidence supporting
the current model design.

The detector map showed the strongest contribution
to overall lesion tracking performance. Template
matching, mask-weighted loss and random crop shift
also contributed to localization accuracy.

Direct follow-up features showed a comparatively
small contribution and may be investigated further
if architectural simplification becomes a priority.

Given the observed performance differences and
the limitations of the study, no component removal
is recommended before the final project submission.

## 12. Supporting results

- bootstrap_results.csv
- hit_transitions.csv
- subgroup_analysis.csv
Individual lesion-level results are retained separately and are not included in this repository.


## 13. Reproducibility

Included scripts:

- train_ablation.py
- train_shift_ablation.py
- analyze_ablation.py
- analyze_subgroups.py

The configs directory contains the recorded experimental
configurations with anonymized, project-relative paths.

Set LESION_TRACKING_PROJECT to the project data directory
before running the scripts.

Reproduction requires the corresponding repository version,
pretrained encoder, cached crops, detector maps and original
training configuration.

The analysis scripts require validation prediction CSV files
from the corresponding training runs. Run directory names
may need to be updated after retraining.

The packaged scripts have not been independently rerun
after path adjustments.
