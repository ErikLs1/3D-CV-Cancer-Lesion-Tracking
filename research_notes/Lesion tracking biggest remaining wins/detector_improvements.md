# Detector improvements for a click-based longitudinal lesion tracker

Scope: how to make the follow-up (FU) lesion-probability map more useful to the tracking head. That means fewer false alarms at the same recall, better recall for lesions under 10 mm, and above all a map specific to THE clicked lesion. Use-time constraint: only the BL CT, the FU CT and the BL click. Project numbers quoted below (v3 detector, oracle maps, miss breakdown) come from the assignment brief, not from external sources.

Search budget note: about 20 searches and fetches. Several PDFs could not be parsed (BiCC full tables, uncertainty-SVM paper 2101.04386, FreeTumor's false-positive figure), so some numbers are abstract-level only and are flagged as such. Earlier notes in `research_notes/Click based lesion tracking improvements/` already cover LesionLocator, ULS23, nnInteractive, VISTA3D and DeepLesion detectors. They are not repeated here except where needed.

## Longitudinal / BL-conditioned detection and a promptable "matching FU lesion" network

### Takeaway
Conditioning on the prior scan reliably raises recall: SimU-Net lung recall +9.4% relative to a single-scan U-Net. It does not by itself cut false positives: SimU-Net precision fell 3.6% relative. Making the output specific to one lesion needs explicit prompts. The best public recipe is the autoPET IV winner (LongiSeg-promptable): a shared-weight encoder over [BL, BL-click Gaussian] and [FU, FU-prompt Gaussian], difference weighting at skip connections, synthetic longitudinal pretraining, and 50/50 GT-sampled vs registration-derived prompt simulation. That recipe's fully automatic lesion detection rate is only 77.7%, and no single-click segmenter tolerates prompt errors above about 10-20 mm. Such a network should therefore complement the heatmap head as an extra input channel, not replace it.

### Cited Findings
**SimU-Net (prior + current scans in one network, Joskowicz group)**
- Liver (MedIA 2023, Szeskin et al.). SimU-Net is a multi-channel 3D R2U-Net trained on pairs of registered prior and current CECT scans. Results on 385 train/val and 249 test pairs (3,491 lesions, 71 patients), lesions over 5 mm: detection recall 0.86±0.14, precision 0.74±0.23, Dice 0.82±0.14, matching precision 0.86 / recall 0.90 — [HUJI CRIS record](https://cris.huji.ac.il/en/publications/liver-lesion-changes-analysis-in-longitudinal-cect-scans-by-simul/)
- Lung metastases (J Thorac Imaging 2024/2025, vol 40(2), Kenneth Portal et al.). Data: 5,040 lesions, 344 pairs, 79 patients. SimU-Net recall 0.93±0.13, precision 0.79±0.24, Dice 0.84±0.09. Against a standalone 3D U-Net on each scan: recall +9.4%, Dice +2.4%, surface distance −15.4%, but precision −3.6% (all relative differences) — [HUJI CRIS record](https://cris.huji.ac.il/en/publications/metastatic-lung-lesion-changes-in-follow-up-chest-ct-the-advantag/)
- Both SimU-Net variants require registered pairs. Registration quality is part of the method — [HUJI CRIS liver record](https://cris.huji.ac.il/en/publications/liver-lesion-changes-analysis-in-longitudinal-cect-scans-by-simul/)

**Difference weighting (LongiSeg lineage, DKFZ)**
- The Difference Weighting Block originated for longitudinal MS lesion MRI (Rokuss, Kirchhoff et al., arXiv 2409.13416). BL and FU are encoded into latent space and the block merges them into a temporally informed representation. Code: MIC-DKFZ Longitudinal-Difference-Weighting repo — [arXiv 2409.13416](https://www.arxiv.org/abs/2409.13416)
- Promptable LongiSeg (Kirchhoff et al., arXiv 2605.23118), architecture:
  - Prompts are Gaussian heatmaps (σ = 1, peak 1), concatenated channel-wise: X0 = [I0, G(p0)], Xt = [It, G(pt)].
  - Both pairs pass through one shared-weight Residual Encoder U-Net.
  - Difference weighting at all skip connections: x't = xt·InstNorm(xt − x0) + xt — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- Prompt simulation: 50% of training FU prompts are sampled inside the GT mask (probability ∝ 1/d² to the centroid). 50% are the registered FU point, which may fall outside the lesion. No noise magnitudes are given — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- Prompt robustness: a model trained on perfect centre prompts scored 45.8 DSC on realistic off-centre prompts, against 58.5 for the full model. No Dice-vs-displacement curve is given — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- Ablation (autoPET IV validation, DSC / NSD / LDR) — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1):

  | Variant | DSC | NSD | LDR |
  |---|---|---|---|
  | Single timepoint | 55.8 | 69.6 | 76.1 |
  | Naive BL+FU concatenation, from scratch | 54.0 | 67.0 | 76.0 |
  | Concatenation + prompt simulation + pretraining | 56.5 | 70.6 | 77.7 |
  | Full (difference weighting + prompt simulation + pretraining) | 58.5 | 72.3 | 78.8 |

  Difference weighting over plain concatenation: +2.0 DSC, +1.1 LDR. No size-stratified results; LDR formula not given.
- Automatic tracking test results: proposed 60.7 DSC / 77.7 LDR, a uniGradICON + segmentation baseline (Hering et al.) 56.6 / 76.7, LesionLocator 44.1 / 61.1. Synthetic longitudinal pretraining (2,606 synthetic pairs) gave up to +4.5 Dice. Code, model and data "will be released" at github.com/MIC-DKFZ/LongiSeg. No licence is stated; the paper itself is CC BY-NC-SA 4.0 — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- In the autoPET IV challenge version, initialisation from nnInteractive weights gave 59.28 Dice, LesionLocator weights 59.57, synthetic longitudinal pretraining 62.89, and the final model 63.71 — [arXiv 2509.00613](https://arxiv.org/html/2509.00613v1) (as recorded in the earlier project notes)

**Prompt-error robustness of single-click segmenters**
- ULS23 baseline on longitudinal melanoma CT (Tübingen, 300 scans), 30 lesions shifted 0-50 mm in 5 mm steps: correct assignment 100% at 0 mm, under 50% by 10 mm, virtually none beyond 25 mm. Dice collapses at about 20 mm (sharp threshold) — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- The same paper reports a long tail of registration errors with a "non-trivial number" above 10 mm. Its suggested remedies: varied lesion positions during training (less centre bias), end-to-end longitudinal models, and multi-timepoint channels — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- Deep Lesion Tracker (siamese, CVPR 2021): mean centre error 7 mm, 88% accuracy on an external set of 100 longitudinal studies — [DLT CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Cai_Deep_Lesion_Tracker_Monitoring_Lesions_in_4D_Longitudinal_Imaging_Studies_CVPR_2021_paper.pdf)
- 3D siamese pulmonary-nodule re-identification without registration: nodule detection sensitivity 94.7% on an independent test set. The abstract reports no FP rate — [arXiv 1912.10525](https://arxiv.org/abs/1912.10525v1)

### Inferences
- **Generic BL conditioning raises recall, not precision.** SimU-Net's pattern (recall up, precision slightly down) suggests that adding the BL crop to the generic detector would mainly raise recall. It would not solve the 7.0 false alarms per crop. Specificity to the clicked lesion has to come from the click.
- **Proposed "matching FU lesion" network (LongiSeg-style, own prompts).**
  - Inputs: [FU crop, Gaussian at the uniGradICON start] and [BL crop, Gaussian at the click] through a shared encoder (nnFoundationCNN init is natural), with difference weighting at skips.
  - Target: the mask of the tracked FU lesion only.
  - Prompt width: use a wider Gaussian than σ = 1 voxel (e.g. σ ≈ start-error scale, 5-10 mm), or a distance channel, because the FU prompt is always registration-derived at use time.
- **Use the other FU lesions as labelled negatives.** The project has masks for all FU lesions, including about 640 non-tracked ones. A three-class target (this lesion / other lesion / background), or a penalty on probability mass in other lesions, would directly supervise the 56 "landed in another lesion" misses. No published method was found that does exactly this (see Gaps).
- **Prompt simulation for this project.** Keep LongiSeg's 50/50 idea but adapt it:
  - Half of the FU prompts: the actual OOF uniGradICON starts.
  - The other half: GT-mask samples plus synthetic offsets drawn from the empirical start-error distribution, including the >10 mm tail.
  - The 45.8 vs 58.5 DSC gap shows that training only on clean prompts is a large mistake.
- **Complement, not replace.**
  - ULS23 assignment drops below 50% by 10 mm of offset, LongiSeg's automatic LDR is about 78%, and most of the 86 far misses start more than 10 mm off. A promptable segmenter alone will fail exactly where the head's template matching and distance channel matter.
  - Best use: an extra input channel for the heatmap head (trained OOF, as with the v3 maps), possibly alongside the generic v3 map. The head then learns when to trust it. This mirrors the earlier project finding that blob rules lose to the head 75-90% of the time.
- **Pretraining cost.** Synthetic longitudinal pretraining was worth up to +4.5 Dice for LongiSeg. A cheap analogue: build pseudo-pairs by deforming a single FU crop (elastic deformation plus intensity change, lesion grow/shrink) and pretrain the promptable network on them.

### Gaps
- No published Dice/LDR-vs-prompt-displacement curve for a model trained with registration-derived prompts. Only the single 45.8 vs 58.5 comparison exists.
- No size-stratified (<10 mm) results for LongiSeg or SimU-Net.
- The LongiSeg-promptable weights were not yet confirmed released, and the licence is unknown (paper text says "upon acceptance").
- No paper found that trains a promptable longitudinal segmenter with explicit "other lesion" negatives, or that feeds its output into a downstream matching head. The proposal above is an inference.
- No primary source on "prior-aware lesion detection" for whole-body CT beyond SimU-Net (liver, lung) and LongiSeg.

## False-positive reduction

### Takeaway
Three things reliably cut FPs at roughly constant recall: a second-stage classifier on candidate patches (−64% FPs in a liver two-stage system), uncertainty or shape features fed to a light classifier (~90% of FPs removed in liver CT), and simple size filters (precision 62.4→70.0% at unchanged recall). Recall-only instance losses (CC-DiceCE, partly blob loss) raise recall but can sharply lower precision; the bidirectional BiCC loss tunes this trade-off. The project's own oracle numbers say recall matters more than precision for tracking. FP reduction should therefore feed a soft score to the head rather than delete blobs.

### Cited Findings
- **Two-stage liver lesion detection with reclassification** (non-contrast CT; 1,631 patients; 331 test cases, 606 lesions):
  - FPs: 39 → 14 (diagnosis) and 47 → 15 (screening) over 331 scans after adding the reclassifier.
  - Precision: 80.5 → 84.9% (diagnosis), 76.1 → 80.8% (screening).
  - Malignant screening FPs: 36 → 10.
  - Second stage: 16×128×128 patches around each proposal, voxels outside the liver masked, 10 TTA patches per lesion.
  - "Lesion-shuffle" augmentation pastes lesions into negative patches and replaces lesions with normal texture. Without it FNs rose sharply (94 vs 56 in diagnosis).
  - No size-stratified results.
  - — [arXiv 2306.16036](https://arxiv.org/html/2306.16036v1)
- **Uncertainty-based FP filter** (liver lesion CT): an SVM trained on features from the network's uncertainty map plus shape attributes removes about 90% of FP detections on the test set. FPs tend to be smaller than TPs. The authors argue it needs less data than a CNN second stage. Abstract/snippet level; full tables not extracted — [arXiv 2101.04386](https://arxiv.org/pdf/2101.04386v1)
- **Size filter** (nnU-Net, pheochromocytoma CT): dropping predictions under 250 voxels raised precision from 62.4% to 70.0% with recall unchanged at 64.1% — [arXiv 2402.08697](https://arxiv.org/pdf/2402.08697)
- **LUNA16-style CADe** (candidate detector + 3D FP-reduction CNN, LIDC-IDRI): 93.4% sensitivity for nodules under 6 mm at 1.0 FP/scan (search snippet) — [arXiv 2001.04537](https://arxiv.org/pdf/2001.04537.pdf)
- **Instance-level losses**
  - Blob loss (Kofler et al., IPMI 2023): lesion-wise F1 gains over soft Dice of about +5% (MS lesions), +3% (liver tumour) and +2% (microscopy) — [arXiv 2205.08209](https://arxiv.org/abs/2205.08209)
  - CC-DiceCE (Bouteille et al., ISBI 2026): increases recall with minimal Dice loss "at the cost of slightly more false positives". It beat blob loss on most datasets — [arXiv 2511.17146](https://arxiv.org/html/2511.17146v1)
  - BiCC (Bouteille et al., arXiv 2609.30223):
    - Blob loss and CC-DiceCE build components only from annotations, so FP components get no instance-level penalty.
    - BiCC matches GT and predicted components, scores each at its own scale, and an α parameter tunes precision against recall.
    - CC-DiceCE loses up to 0.363 precision.
    - BiCC beats CC-DiceCE in lesion F1 on 4/5 datasets and blob loss on 5/5, and is significantly better than DiceCE on 3/5 (tie on 2), in nnU-Net 5-fold CV.
    - Code: github.com/TIO-IKIM/BiCC-Loss. Dataset names and exact per-dataset numbers could not be extracted.
    - — [arXiv 2609.30223](https://arxiv.org/abs/2609.30223)
- **Ensembles and uncertainty**
  - Ensembling raised MS-lesion F1 by about 1% on each test set (MRI, Shifts) — [arXiv 2206.15407](https://arxiv.org/pdf/2206.15407)
  - Deep ensembles gave better uncertainty than MC dropout for white-matter lesions; one paper defines a detection-disagreement uncertainty from IoU across ensemble members — [search result, arXiv 2407.16367](https://arxiv.org/pdf/2407.16367v1)
  - I found no CT study with lesion-wise F1 before and after ensemble/MC-dropout FP filtering.

### Inferences
- **v3's FP rise looks like the CC-DiceCE effect.** FPs went from 2.6 to 7.0 per crop while small-lesion recall went from 58 to 83%. That pattern matches a lesion-level loss whose instance terms come only from GT components; BiCC's analysis describes exactly this failure mode. Switching the lesion-level loss to a bidirectional form, or adding an FP-component term over predicted components that miss every GT lesion, is the most direct cheap fix. Then tune α on CV tracker hit, not detector F1.
- **Delete blobs only with care.** The oracle says a 60%-recall map with no FPs gives 78% hit, below the current 88.9%. Recall loss costs far more than FPs.
- **Second-stage classifier: keep it soft.**
  - Classify each v3 blob from a small patch (e.g. 32-48 mm, FU only), plus blob features: size, max/mean probability, TTA variance, organ from TotalSegmentator.
  - Write the score back as a "lesion-likeness" channel, or reweight the blob's probability. Do not threshold.
  - Train it OOF on the same folds. Hard negatives are v3 FPs; positives are all FU lesions, including the 640 non-tracked ones.
- **Uncertainty is nearly free.** 8-flip TTA variance per blob is a ready-made uncertainty feature; the 90% FP-removal result in liver CT used similar features. Inference: at test time, a 5-fold ensemble of v3 should lower FP blobs (they are less consistent across models), but OOF train maps cannot use a cross-fold ensemble without leakage. Use multiple seeds within each fold instead, or accept a train/test map distribution shift.
- **Size filter is probably harmful here.** The size filter is the cheapest FP remover but conflicts directly with the <10 mm goal. Use organ-specific minimum sizes only if CV confirms.

### Gaps
- Full BiCC tables (datasets, per-size effect) could not be extracted from the PDF.
- No CT whole-body lesion study reports FP-reduction effects stratified by lesion size under 10 mm.
- No quantitative evidence on fold-ensemble FP reduction for CT lesion detection.
- No study links detector FP rate to downstream tracking accuracy. The project's own oracle numbers are the best evidence.

## Small-lesion recall

### Takeaway
Synthetic lesion insertion is the best-evidenced lever for small and early lesions:
- FreeTumor raised small (<2 cm) tumour sensitivity from 49.7% to 66.1%.
- DiffTumor reports up to +28.6% early-tumour sensitivity.
- TumorCP copy-paste gives +6-7 Dice on KiTS19 (+21.9 at 10% data).
- Synthetic tumours at three times the real count matched or beat a model trained on far more real scans.

All of these synthesis methods target organ tumours (liver, pancreas, kidney, lung), not lymph-node or soft-tissue melanoma metastases. Copy-paste of the project's own lesions, including the 640 non-tracked FU lesions, is the most transferable form. Lesion-wise losses and oversampling (already in v3) give smaller gains of a few F1 points.

### Cited Findings
- **FreeTumor** (Wu et al., arXiv 2502.18519):
  - Training data: 161,310 public CT volumes from 33 sources (2.3% with annotated tumours); recognition training data expanded more than 40×.
  - Small (<2 cm) tumour sensitivity: 49.7% → 66.1% (+16.4, p < 1.45×10⁻³). By type: liver +22.9, pancreas +10.3, kidney +16.7, lung +17.8, COVID +14.1.
  - Synthetic tumours are filtered with the segmentation model as discriminator.
  - Radiologists (13) detected synthetic tumours with 51.1% sensitivity.
  - FP/specificity changes are in an extended-data figure I could not read.
  - Code, data and models: github.com/Luffy03/FreeTumor; licence not stated.
  - — [arXiv 2502.18519](https://arxiv.org/html/2502.18519v1)
- **DiffTumor** (Chen et al., CVPR 2024): early tumours (<2 cm) look similar across organs, so one diffusion model generalises across organs. Reported gains: up to +28.6% early-tumour detection sensitivity, +10.7% DSC on organs with few training tumours, about 100 ms per synthetic tumour — [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_Towards_Generalizable_Tumor_Synthesis_CVPR_2024_paper.pdf); [arXiv 2402.19470](https://ar5iv.labs.arxiv.org/html/2402.19470)
- FreeTumor notes that DiffTumor (trained on 360 labelled volumes) does not apply to lung or COVID lesions. SynTumor (handcrafted, liver only) dropped from 60.2% to 52.8% LiTS Dice when scaled to large data — [arXiv 2502.18519](https://arxiv.org/html/2502.18519v1)
- **Pixel2Cancer** (MICCAI 2024; cellular automata with growth, invasion and death rules): liver tumour DSC 58.9 / NSD 63.7, +4.4 DSC over Hu et al. Training only on synthetic tumours beat training on real ones for small-tumour detection, but exact numbers are in figures I could not access. Code: github.com/MrGiovanni/Pixel2Cancer — [arXiv 2403.06459](https://arxiv.org/abs/2403.06459v2)
- **TumorCP** (MICCAI 2021; intra- and inter-patient copy-paste plus spatial, gamma and blur transforms, nnU-Net on KiTS19):
  - +6.24 tumour Dice (intra-patient, rigid) and +7.12 (inter-patient plus tumour augmentations); +21.87 with 10% labelled data.
  - The authors acknowledge copy-paste artefacts.
  - Code: github.com/YaoZhang93/TumorCP.
  - — [arXiv 2107.09843](https://arxiv.org/abs/2107.09843)
- **Scaling with real vs synthetic data** (Chen et al., ICCV 2025): on 3,000 proprietary annotated pancreatic-tumour scans, performance plateaus beyond about 1,500 scans. Adding synthetic tumours (3× the real count) matched or beat performance with only 500 real scans. AbdomenAtlas 2.0: about 10k CT scans with 13,223 manually annotated tumour instances across six organs — [arXiv 2510.14831](https://arxiv.org/html/2510.14831v2); [search result summary](https://www.cs.jhu.edu/~alanlab/Pubs25/chen2025scaling.pdf)
- **Size gap in liver detection:** sensitivity 52.0% for tumours under 5 mm radius vs 91.6% above 5 mm (search snippet attributed to the JHU tumour-synthesis line of work; not verified in the full text) — [arXiv 2409.06035](https://arxiv.org/pdf/2409.06035v1)
- **Instance losses for small lesions:** CC-DiceCE targets small cerebral lesions and raises recall with a slight FP increase. BiCC adds FP control. Blob loss gives +3% F1 for liver tumours — [arXiv 2511.17146](https://arxiv.org/html/2511.17146v1); [arXiv 2609.30223](https://arxiv.org/abs/2609.30223); [arXiv 2205.08209](https://arxiv.org/abs/2205.08209)

### Inferences
- **Copy-paste of the project's own lesions is the most transferable form.** v3 already oversamples small lesions (weight 3, 50% of patches) and reached 83% recall under 10 mm. Further gains are most likely from more distinct small-lesion examples, not more repeats of the same ones.
  - Source lesions: autoPET BL and FU lesions, including the 640 non-tracked FU lesions.
  - Paste them, optionally shrunk, into the same organ class (TotalSegmentator mask), with intensity matching and Gaussian boundary blending.
  - This is a small-lesion-heavy analogue of TumorCP, and it avoids the domain gap of JHU organ-tumour generators.
- **Lesion-shuffle cuts FPs as well.** The "lesion-shuffle" from the two-stage liver paper (replace a lesion with normal texture to make a hard negative) works for the same augmentation and directly targets FPs. That makes it a good fit for this detector, which needs both more recall and fewer FPs.
- **Higher resolution: likely small gain.** At 1 mm isotropic, a 5 mm lesion spans about 5 voxels. Inference: resolution is probably not the main limit, but nnU-Net-style deep supervision at full resolution and no strided first stage matter more than going sub-mm. No direct evidence was found.
- **Diffusion or cellular-automata synthesis is medium-cost and uncertain for melanoma.** It is worth trying only if copy-paste plateaus. FreeTumor is the only one with released models covering lung; DiffTumor does not apply to lung.

### Gaps
- No synthesis paper covers lymph-node or subcutaneous metastases, the probable bulk of melanoma lesions. The autoPET organ distribution was not checked in this round.
- Specificity and FP effects of synthetic training (FreeTumor extended-data figure, DiffTumor) were not extracted.
- Licences for FreeTumor, DiffTumor and Pixel2Cancer code and weights were not verified. JHU AbdomenAtlas data terms were not checked.
- No direct evidence on input resolution (1 mm vs 0.7 mm) for small-lesion recall in CT.

## Using the extra ~640 non-tracked FU lesions and public data

### Takeaway
More annotated lesions help until saturation: about 1,500 scans for pancreatic tumours in one study, and the project's ~196 patients are far below that. Small, data-starved regimes gain the most from augmentation (TumorCP +21.9 Dice at 10% data). The 640 non-tracked FU lesions are valuable three ways: positives for the generic detector, sources for copy-paste, and "other lesion" negatives for a clicked-lesion-specific network. Public lesion datasets (ULS23 pool ~38.7k lesions, AbdomenAtlas 2.0, DeepLesion, LiTS, MSD) can pretrain the detector, but they are mostly non-commercial (CC BY-NC-SA) and partly organ-tumour-only.

### Cited Findings
- Performance plateaus beyond about 1,500 annotated scans (pancreatic tumours, one proprietary dataset). Synthetic data steepens the scaling curve — [arXiv 2510.14831](https://arxiv.org/html/2510.14831v2)
- Low-data regimes benefit most from object-level augmentation (TumorCP +21.87 Dice with 10% of KiTS19) — [arXiv 2107.09843](https://arxiv.org/abs/2107.09843)
- ULS23 training pool:
  - About 38,693 lesions (KiTS21, LiTS, NIH-LN, LIDC-IDRI, MSD, Radboudumc bone/pancreas, DeepLesion3D, partially annotated DeepLesion 2D).
  - Data on Zenodo under CC BY-NC-SA 4.0.
  - The baseline is a click-centred nnU-Net ResEnc (single lesion per VOI).
  - — [arXiv 2406.05231](https://arxiv.org/html/2406.05231v2) (as recorded in the earlier project notes)
- AbdomenAtlas 1.1 (9,262 CT, 25 structures plus pseudo labels for 7 tumour types) underpins SuPreM supervised pretraining. A model pretrained on 21 volumes / 672 masks transferred similarly to one self-supervised on 5,050 volumes — [arXiv 2501.11253](https://arxiv.org/html/2501.11253v1)
- AbdomenAtlas 2.0: about 10k CT scans, 13,223 annotated tumour instances across six organs; about +2% tumour Dice on external sets — [arXiv 2510.14831](https://www.arxiv.org/pdf/2510.14831)
- LongiSeg's synthetic longitudinal pretraining (2,606 pairs) gave up to +4.5 Dice. Generic promptable weights (nnInteractive, LesionLocator) as initialisation gave less — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1); [arXiv 2509.00613](https://arxiv.org/html/2509.00613v1)

### Inferences
- **Non-tracked lesions should always be positives in the generic detector.** If they were ever treated as background or ignored, the detector learned to suppress real lesions. That would raise "unmarked lesion" near misses and blur the FP count, since some "false alarms" may be real non-tracked lesions. Check whether the 7.0 FP/crop is measured against all FU masks or only tracked ones.
- **In the promptable network, the same lesions become "other lesion" negatives.** That converts the 640 lesions into direct supervision against the "landed in another lesion" failure mode.
- **Public-data pretraining: medium priority.** The encoder is already nnFoundationCNN-pretrained. Inference: a further step of whole-crop lesion pretraining on the ULS23 pool, then fine-tuning on autoPET, is plausible for small lesions. No CT evidence isolates the small-lesion gain, and licences restrict commercial use.
- **Priority ranking for this project (inference):**
  1. Bidirectional or FP-aware lesion loss (BiCC), tuned on tracker hit. Cheap; directly targets the v3 FP rise.
  2. Clicked-lesion-specific promptable network as an extra head channel, trained with realistic start prompts and other-lesion negatives. Targets the 56 + 48 + 26 near-lesion misses.
  3. Copy-paste plus lesion-shuffle augmentation using all ~2,600 autoPET lesions.
  4. Soft second-stage blob classifier with TTA uncertainty.
  5. Diffusion synthesis or public-data pretraining.

### Gaps
- No public study quantifies the effect on detection of adding non-tracked or new lesions from the same longitudinal cohort.
- No CT evidence isolates the small-lesion gain from public-lesion pretraining.
- AbdomenAtlas 2.0 and FreeTumor data licences were not verified. DeepLesion's NIH terms were not rechecked.
