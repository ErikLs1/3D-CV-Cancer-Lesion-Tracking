# Click-only deployment gaps for a click-based CT lesion tracker (autoPET IV / Tübingen melanoma)

Scope: what changes when the only inputs are BL CT, FU CT and one radiologist click. Facts from the project brief (dated 2026-11-24) are marked "(project brief)". Everything else has a source link. Inferences are kept in their own subsections. Research stopped after about 18 tool calls. Several primary PDFs (the DLT and uniGradICON full texts, and the Kirchhoff 2026 PDF) could not be text-extracted, so some numbers come from the HTML versions or search snippets. Those are flagged.

## Q1. Click imprecision: how far off-centre real clicks are, how promptable models are trained to tolerate it, and what it costs

### Takeaway
I found no study that measures how far radiologists' single clicks land from the lesion centre in 3D CT. That number has to be inferred, or measured in-house. The best direct evidence on cost comes from two papers. Rocholl et al. 2025, on the same Tübingen melanoma data, shows a centred-VOI pipeline drops below 50% correct correspondence at a 10 mm offset. Kirchhoff et al. 2026 (autoPET IV winner) shows that training only on perfect centre prompts loses about 13 Dice points on realistic off-centre prompts. The fix that works is a 50/50 prompt mix: half sampled inside the mask with 1/d² weighting, half from the imperfect registered point.

### Cited Findings
- **Rocholl et al. 2025 (Radboudumc), "Unstable Prompts, Unreliable Segmentations".**
  - Data: the public Tübingen longitudinal melanoma CT set (300 scans in their description; portal-venous phase; 3 mm slices).
  - Model: the ULS23 baseline (nnU-Net v1, 3D Residual Encoder U-Net). It takes a fixed 256×256×128-voxel VOI and assumes the lesion is centred.
  - Correspondence rule: the connected component closest to the VOI centre gets the lesion ID.
  - [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- **Rocholl displacement experiment.**
  - Protocol: the 30 best-segmented lesions, shifted 0–50 mm in 5 mm steps, each along the vector from its true centroid toward the volume centre.
  - Dice: roughly stable below about 20 mm, then collapses to near zero.
  - Correspondence: 100% correct at 0 mm, **below 50% by 10 mm**, and virtually none beyond 25 mm. False negatives dominate at large shifts.
  - [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- **Rocholl, other numbers.**
  - Registration-propagated FU centroids have a long-tailed error distribution, with a "non-trivial number" of lesions above 10 mm (no percentage given).
  - Correspondence failures (incorrect plus false negatives) were 26.3% at BL and 31.8% at FU.
  - The authors blame the cascade of separate steps and recommend end-to-end longitudinal models.
  - [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- **Kirchhoff, Rokuss, … Maier-Hein 2026, "Exploiting Longitudinal Context in Clinician-Verified Interactive Lesion Tracking" (DKFZ; arXiv 2605.23118, CC BY-NC-SA 4.0; code at MIC-DKFZ/LongiSeg).**
  - Workflow: uniGradICON proposes a FU point, and the clinician accepts or corrects it. The model then segments the FU lesion from that prompt plus the BL scan.
  - Training prompts (the 50/50 scheme): **half are sampled from the GT mask with weight 1/d²**, where d is the distance to the centroid. **The other half are the registration-propagated FU point**, which can fall outside the lesion.
  - [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- **Kirchhoff 2026, cost of centre-only training.**
  - Training only on perfect centre prompts gives **45.8 DSC** on realistic off-centre registration prompts, described as "catastrophic degradation".
  - The full prompt-simulation model gives **58.5 DSC** in the same ablation.
  - nnInteractive drops to 43.3 DSC in automatic (registration-prompted) tracking, which the authors attribute to off-centre prompts.
  - [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- **Kirchhoff 2026, main results (DSC / NSD / lesion detection rate).**
  - autoPET IV test, automatic: proposed 60.7/69.5/77.7; Hering et al. 56.6/65.9/76.7; LesionLocator 44.1/51.7/61.1.
  - autoPET IV test, verified (clinician-corrected point): proposed 73.7/84.0/95.5; ULS 68.7/79.7/93.3; nnInteractive 59.6/66.6/80.6.
  - The paper reports first place in the MICCAI autoPET IV challenge.
  - [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- **Rokuss, Kirchhoff, Isensee, Maier-Hein (autoPET IV submission).**
  - Prompts are generated online during training, using the official challenge simulation plus an extra 80%/20% sampling strategy.
  - Euclidean distance transform (EDT) prompt encodings consistently beat Gaussian kernels.
  - [arXiv 2508.21680](https://arxiv.org/html/2508.21680v1)
- **nnInteractive (Isensee et al. 2025).** Trains with simulated user agents (random, "sunk-cost" corrective, and single-optimal-prompt agents), arguing that real users prompt in consistent patterns. — [arXiv 2503.08373](https://arxiv.org/pdf/2503.08373)
- **Deep Lesion Tracker (DLT, Cai et al., CVPR 2021).**
  - Defines the GT centre as the mean of the 4 RECIST endpoints and the radius as half the long diameter.
  - Claims robustness to inaccurate initial centres. Mean centre error is about 7 mm.
  - [arXiv 2012.04872](https://arxiv.org/abs/2012.04872v2)
  - I could not fetch the exact jitter protocol (the brief's "0.25 × radius"). Treat that figure as unverified here.
- **RECIST inter-observer variability (proxy evidence only, not click position).**
  - Single-lesion inter-observer diameter variability was 4.3–11.4% (mean 7.1%). Variability in the change of sum of diameters was 24%.
  - [PMC3423763](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3423763/)
  - Measurement error falls with larger size, smooth contours and reader experience. — [RSNA 2012 abstract](https://archive.rsna.org/2012/12026368.html)
- **LesionLocator (CVPR 2025).**
  - Mask prompts outperformed point-based propagation for tracking. 2D point prompts performed poorly.
  - Code, weights and the synthetic 4D data are released.
  - [arXiv 2502.20985](https://arxiv.org/html/2502.20985v1); [GitHub](https://github.com/MIC-DKFZ/LesionLocator)

### Inferences
- **Small lesions make jitter expensive.** 69% of test lesions are under 10 mm (project brief), so their radius is usually under 5 mm. A 3–5 mm off-centre click is therefore comparable to the lesion radius. A real click on a small lesion may even land outside it, or on its edge in the slice where the reader happened to be.
- **Expected cost.** I expect the hit rate to drop materially for small lesions under 3–5 mm jitter unless the model is trained for it. Rocholl's "below 50% at 10 mm" is an upper bound on severity, because ULS23 was never trained for shifted VOIs. The project tracker re-localises with an FU detector map in a 128 mm crop, so its degradation is probably gentler than Rocholl's. That is not demonstrated.
- **Make the jitter test realistic.**
  - Sample clicks inside the BL mask with 1/d² weighting (the Kirchhoff train distribution).
  - Also add an isotropic offset of up to 3–5 mm, plus an "in-plane only" variant. Radiologists click on an axial slice, so the z error is likely tied to the slice the reader views. At 3 mm slices, z error can be ±1.5 mm or more.
  - Report the hit rate stratified by lesion size (<10 mm vs ≥10 mm).
- **Train for robustness by copying the Kirchhoff 50/50 scheme on the BL side.**
  - Feed the encoder/head BL crops centred on jittered clicks (1/d²-weighted inside the mask), with no true-centre crops half the time.
  - Also randomise the registration start, for example by registering from a jittered click.
  - Consider EDT click encoding if the click is passed as a channel (Rokuss).
- **Grouping assumption (share_mm 40 → 0).** Cubes centred on the mean of TRUE centres of grouped lesions leak GT information. With share_mm 0 each click gets its own cube. That changes the registration context (smaller or differently centred field of view), but it is the honest deployment setting. It must be measured, because no literature covers it.
- **Remove the mask-based rigid fallback.** It is unusable at deployment. Replace it with a click-only fallback, for example landmark + host-organ start, or a cube-around-click rigid registration.

### Gaps
- No peer-reviewed measurement of 3D click-to-centroid distance for radiologists placing a single seed point on CT lesions. I searched for RECIST/seed-point variability and found only diameter-length variability.
- ULS23 click/VOI jitter training details and any ULS23 user study were not retrieved.
- SAM-Med3D click simulation specifics were not retrieved.
- The DLT jitter magnitude and its accuracy-vs-offset curve were not retrieved (the PDF exceeded the fetch size limit).

## Q2. Cheap fix for off-centre clicks: re-centre the click before tracking

### Takeaway
No source directly tests "re-centre the BL click with a segmenter, then track". The indirect evidence favours it. Rocholl shows how sensitive centred-VOI models are to offsets. Kirchhoff's verified mode (a near-centre prompt) is 13 DSC points and 17.8 LDR points above automatic mode. LesionLocator finds that mask prompts beat point prompts. It is cheap to test with the project's own BL detector.

### Cited Findings
- A near-correct prompt lifts the same model from 60.7 DSC / 77.7 LDR (automatic, registered point) to 73.7 DSC / 95.5 LDR (verified point) on autoPET IV. That is a measure of how much prompt quality matters. — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- Mask prompts outperform point propagation in LesionLocator tracking. — [arXiv 2502.20985](https://arxiv.org/html/2502.20985v1)
- Centred-VOI models such as ULS23 "ignore lesions far from the center", which is why the correct component is lost under displacement. — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)

### Inferences
- **Proposed fix:** run the project's own nnFoundation detector, or ULS23 / nnInteractive with the click as a point prompt, on a small BL crop around the click. Take the connected component that contains or is nearest to the click. Replace the click with that component's centroid, or pass the mask.
- **Expected effect:** this should recover most of the jitter loss for lesions that the BL detector segments well. It can hurt when the click sits between two adjacent lesions (the wrong blob is picked) or when the lesion is not detected.
- **Safeguard:** cap the re-centre shift (for example at 10 mm or 1.5 × the estimated radius). If no blob is found, keep the raw click.
- **Implementation:** this is a single extra forward pass on a 64–128 mm crop, likely around 1 s on GPU (unmeasured).
- **Evaluation:** compare jittered vs jittered + re-centred vs true centre on the test split. That isolates the benefit.

### Gaps
- No published ablation of segmenter-based click re-centring before longitudinal tracking was found.

## Q3. Runtime: cutting per-click latency without losing accuracy

### Takeaway
The current ~19 s per lesion on 4 V100s (~86 s on one V100 with io 50) is dominated by instance optimisation. Public documentation suggests IO costs about 1 s per iteration on GPU (docs claim, not peer-reviewed). The reader-study budget is tight: lesion-tracking tools saved about 22 s per lesion (Moltz 2012), and reporting a lesion on a subsequent follow-up took about 6 s with an integrated tool (Sevenster 2015). The practical route is to move whole-study work (TotalSegmentator, whole-body registration, FU detector map) to study-arrival time, and to keep only a small, few-iteration local IO (or none) per click.

### Cited Findings
- **uniGradICON.**
  - Resamples inputs to 175×175×175 (non-isotropic).
  - IO gains: L2R-Abdomen Dice 48.3 → 52.2 (+3.9); COPDGene mTRE 2.26 → 1.40 mm; NLST mTRE 2.07 → 1.77 mm.
  - The paper's HTML and PMC versions report no runtime, IO iteration counts or GPU.
  - [arXiv 2403.05780](https://arxiv.org/html/2403.05780v1); [PMC13242914](https://pmc.ncbi.nlm.nih.gov/articles/PMC13242914/)
- **IO cost per iteration.** The SlicerUniGradICON docs say instance optimisation takes about 1 s per iteration on a GPU. This is documentation, not a benchmark, and it is consistent with the project's ~86 s at io 50 on one V100. — [SlicerUniGradICON GitHub](https://github.com/uncbiag/SlicerUniGradICON)
- **TotalRegistrator (2025), a lightweight CT registration foundation model.**
  - Mean inference is under 2 s at 128×96×160. It is faster than uniGradICON, which needs "significantly more memory and runtime" (plot only, no numbers).
  - Accuracy: in-house intra-patient thick-section DSC 86.7 vs uniGradICON 85.2 vs Elastix 81.4.
  - On AbdomenCTCT inter-patient, uniGradICON is better (48.3 vs 36.2).
  - [arXiv 2508.04450](https://arxiv.org/html/2508.04450v1)
- **Faster IO.** Gradient-projection IO has been proposed for better instance optimisation of deformable registration (no runtime numbers retrieved). — [arXiv 2410.15767](https://arxiv.org/html/2410.15767)
- **multiGradICON** uses IO with 1-LNCC² and MIND-SSC for multimodal generalisation (no timing numbers retrieved). — [arXiv 2408.00221](https://arxiv.org/html/2408.00221v2)
- **DLT** ran 14× faster than a leading registration algorithm on whole CT volumes, with about 5% better centre accuracy (mean ~7 mm). — [arXiv 2012.04872](https://arxiv.org/abs/2012.04872v2)
- **TotalSegmentator.**
  - v1 paper: 34 s (512×512×280) and 53 s (512×512×458) on an RTX 3090 + i9. The search summary attributes these timings to the 3 mm model, which I did not verify in the PDF.
  - Slicer extension guidance (third-party documentation): fast mode 20–30 s with a CUDA GPU and about 1 min on CPU; full resolution 40–50 s on GPU and 40–50 min on CPU.
  - The README notes that v2 runtimes increased because of added classes.
  - `--fast` uses the 3 mm model.
  - [arXiv 2208.05868](https://arxiv.org/pdf/2208.05868); [GitHub](https://www.github.com/wasserth/TotalSegmentator); [SlicerTotalSegmentator](https://github.com/lassoan/SlicerTotalSegmentator); [Slicer forum, fast-mode results are rough](https://discourse.slicer.org/t/totalsegmentator-results-computed-in-fast-mode-are-rough/28768)
- **Reader-study time budgets.**
  - Moltz et al. 2012 (Eur Radiol): 4 radiologists, 52 patients, 139 target lesions. Lesion tracking cut target-lesion assessment time by **38%, or 22 s per lesion**, and reduced inter-reader relative volume difference from 0.171 to 0.10.
  - Sevenster et al. 2015 (AJR): 86 exams, 241 lesions. Per-lesion reporting time was 11.64 s standard, 16.67 s de novo, and **6.36 s on each subsequent follow-up** with a PACS-integrated tool.
  - Sectra claims 15.4 min saved per complex case. This is vendor material and not a per-lesion figure.
  - [publica.fraunhofer.de](https://publica.fraunhofer.de/handle/publica/230058); [AuntMinnie summary](https://www.auntminnie.com/imaging-informatics/advanced-visualization/image-processing/article/15604397/lesion-tracking-tool-boosts-efficiency-in-recist-assessments); [Sectra](https://medical.sectra.com/?p=6935)
- **Older evidence.** A landmark-based semi-automatic tracking tool was evaluated on 96 RECIST lesions in 32 patients. — [Dankerl et al. 2014, Cancer Imaging](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4212533/)

### Inferences
- **Per-click target.** If the tool must beat manual navigation, which takes tens of seconds and is what the 22 s saving replaces, per-click latency should be at most a few seconds. Under about 5 s is a reasonable design target. Sevenster's ~6 s per lesion is the whole reporting act, so the tracking step should be a fraction of that. These are inferences, not published thresholds.
- **Proposed split. At study arrival (PACS pre-fetch or routing trigger, no click needed):**
  1. TotalSegmentator on BL and FU. BL may already be cached from the prior read. Use `--fast` or only the organ subset needed for landmarks.
  2. Organ-landmark start plus one whole-body uniGradICON forward pass, without IO, under 2 s.
  3. The FU detector map over the whole body or relevant regions, optionally with reduced TTA.
  4. Cache all of it.
- **Per click:**
  1. Map the click through the cached whole-body transform.
  2. Optionally run a local IO cube with few iterations (5–15 instead of 50). Ablate io = 0/5/10/20/50 vs hit rate; the uniGradICON paper shows IO gains of a few Dice points or about 0.3–0.9 mm TRE, which may matter less when the detector map does the final localisation.
  3. Read the precomputed detector map in the 128 mm crop and run the small head.
  - Expected per-click latency: well under 5 s on one GPU (unmeasured).
- **TTA.** 8-flip TTA on the detector multiplies cost by 8. Test 1-flip and 2-flip. On a precomputed map this matters only at arrival time.
- **Inference optimisation.** fp16/AMP, torch.compile or TensorRT for the nnU-Net-style detector and encoder typically give constant-factor speed-ups. I found no retrieved peer-reviewed numbers for these models, so treat this as engineering, not evidence.
- **Alternatives worth an ablation:** TotalRegistrator (under 2 s, comparable intra-patient accuracy) or the project's landmark + host-organ start alone.

### Gaps
- No retrieved benchmark of uniGradICON inference seconds with and without IO on a stated GPU. The paper supplement may contain one.
- No retrieved GradICON distillation or coarse-to-fine timing numbers.
- No retrieved TensorRT/fp16 speed-up numbers for nnU-Net/nnFoundation.
- No published per-click latency acceptability threshold from a radiologist study.

## Q4. Vanished / resolved lesions and confidence ("not found")

### Takeaway
Vanished lesions are a large share of the real case mix. In the Tübingen data, Rocholl's pipeline had 31% true negatives at FU, versus 0% at BL. The current evaluation excludes them, so every reported hit rate is conditional on "lesion still exists". Published trackers handle absence implicitly: an empty prediction, no component near the prompt, or a score threshold. None of the retrieved 2023–2026 lesion-tracking papers reports calibrated confidence or risk-coverage curves.

### Cited Findings
- In the Tübingen set, the "true negative" share (BL lesion with no FU counterpart) was **31% at follow-up** vs 0% at baseline. — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- **Tübingen dataset paper (Scientific Data, 18 May 2026, vol 13, art. 1139).**
  - 300 patients, 600 CT studies, 7,182 manually segmented lesions: **4,079 at BL and 3,103 at FU**.
  - Correspondence labels: persistence, regression, merging, new appearance (counts not in the abstract).
  - [Univ. Lübeck record](https://research.uni-luebeck.de/en/publications/a-longitudinal-whole-body-ct-dataset-with-manually-annotated-tumo/); [Nature article](https://www.nature.com/articles/s41597-026-07466-y)
- **Kirchhoff 2026 and absence.** The paper names vanishing lesions as a challenging scenario and says its paradigm "gracefully handles" them. It does not describe how absence is detected or scored, and it gives no confidence output or reader study. — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- **Rocholl, correspondence rule.** Nearest-component assignment yields a false negative when no component is found, so absence is implicit in an empty mask. — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)
- **Uncertainty for pretrained registration models.** An inference-time, model-agnostic method uses transformation equivariance (perturb the inputs, compare the outputs) to flag unreliable predictions without retraining. It is directly applicable to uniGradICON. — [arXiv 2509.23355](https://arxiv.org/html/2509.23355v2)
- **Calibrated certification of registration (2D/3D pelvic fluoroscopy).** Calibrated uncertainty bounds covered 93–94% of held-out fragments. The calibration factor was the main driver of near-nominal coverage. — [arXiv 2611.05618](https://arxiv.org/pdf/2611.05618)
- **General method: selective calibration.** A selector is trained so that accepted predictions are calibrated under a coverage constraint. — [arXiv 2208.12084](https://arxiv.org/abs/2208.12084)
- **Risk-coverage use in medical segmentation.** Risk-coverage curves have been used to compare uncertainty measures; entropy gave the lowest selective risk. — [arXiv 2512.13101](https://arxiv.org/pdf/2512.13101)

### Inferences
- **Size of the gap.** The BL→FU lesion count drop (4,079 → 3,103, −24%) is consistent with substantial regression, though merges and new lesions confound it. If roughly a quarter to a third of clicked BL lesions are absent at FU, a tracker that always outputs a coordinate gives a confidently wrong answer on all of them. In deployment the effective accuracy over all clicks could fall far below 82–89% unless "not found" is predicted.
- **Evaluation proposal.** Include vanished BL lesions (correspondence = regression, no FU mask) as "absent" targets.
  - Report (i) the hit rate on present lesions.
  - Report (ii) the AUROC of a presence score for present vs absent.
  - Report (iii) risk-coverage curves, where risk is a miss or a false "found" and coverage is the fraction auto-answered.
  - Report (iv) the ECE of the presence probability.
  - Operating points: for example, the coverage at a 5% error rate.
- **Candidate confidence signals (all click-plus-two-CT compatible):**
  - The FU detector peak probability or blob volume at the predicted location.
  - Agreement between the registration-mapped point and the detector/head prediction (distance in mm).
  - Back-tracking consistency: track FU→BL and check that it returns near the click.
  - Equivariance perturbation spread of the registration ([arXiv 2509.23355](https://arxiv.org/html/2509.23355v2)).
  - The head's own score.
  - Fit a small logistic or isotonic calibrator on validation, then evaluate ECE and risk-coverage on test.
- **What radiologists are likely to accept (inference; no reader study found):**
  - Three states: "found" (shown with the FU mark), "uncertain – check here" (shows the top-k candidates), and "likely resolved / not found" (shows the registered location so the reader can verify absence).
  - This matches Kirchhoff's accept-or-correct "verified tracking" paradigm, where the verified mode gave LDR 95.5 vs 77.7 automatic.

### Gaps
- No 2023–2026 paper was found that reports calibrated confidence, ECE or risk-coverage specifically for longitudinal lesion tracking or lesion-level registration.
- No reader study was found on radiologist acceptance of confidence displays or "not found" outputs in lesion tracking.
- How Kirchhoff 2026 scores absent lesions (LDR definition) is not stated in the HTML.

## Q5. External validation with the same click-only protocol

### Takeaway
The best options are three. PanTrack (pancreatic, out-of-distribution, released by Kirchhoff et al. 2026). DLS / DeepLesion longitudinal (3,891 RECIST-based pairs). Rocholl's own setup on the full Tübingen set, if autoPET IV uses only part of it. Licences need checking for each. DLS gives only RECIST-derived centres and radii (no masks), so "hit inside lesion" must become "within radius".

### Cited Findings
- **DLS (from DeepLesion).**
  - 3,891 lesion pairs: 3,008 train / 403 val / 480 test, inherited from the DeepLesion splits.
  - GT centre is the mean of the 4 RECIST endpoints; radius is half the long diameter.
  - DLT external set (Chang Gung): 536 lesions from 100 longitudinal studies of 86 patients, about 88% accuracy (not public as far as retrieved).
  - [arXiv 2012.04872](https://arxiv.org/abs/2012.04872v2); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Cai_Deep_Lesion_Tracker_Monitoring_Lesions_in_4D_Longitudinal_Imaging_Studies_CVPR_2021_paper.pdf)
- **PanTrack.** 45 pancreatic adenocarcinoma patients, 161 CT exams (2–11 per patient, mean 3.6). Released by the authors and used only for out-of-distribution testing. Kirchhoff automatic 58.2 DSC / 93.7 LDR; verified 60.0 / 94.7. — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1)
- **Tübingen Longitudinal-CT.**
  - Hosted on Tübingen FDAT (v2 published 16 Sep 2025, 51.1 GB, "accessible for free"; copyright University Hospital Tübingen). Explicit licence name not found.
  - The Lübeck article page carries an "all rights reserved, including AI training" notice. That is likely publisher boilerplate for the article, not the data, but it is unresolved.
  - The dataset includes registration-propagated FU centroids. Per project rules those are comparison only, never input.
  - [FDAT record (search snippet; fetch failed)](https://fdat.uni-tuebingen.de/records/75kj1-64747); [Lübeck record](https://research.uni-luebeck.de/en/publications/a-longitudinal-whole-body-ct-dataset-with-manually-annotated-tumo/)
- **Do not confuse with TCIA.** The Tübingen FDG-PET/CT collection on TCIA is a different dataset and requires a TCIA Restricted License Agreement. — [TCIA wiki](https://wiki.cancerimagingarchive.net/x/4IB8Bw)

### Inferences
- **DLS as the main external test.** DLS is the closest public match to "one BL click → FU coordinate", because it is RECIST-based like real reads. It is multi-organ (NIH clinical CT, not whole-body melanoma), so it tests domain shift.
  - DLS has no organ masks: TotalSegmentator must run on it.
  - Slice thickness and field of view vary, so DLS also stress-tests landmark start and registration.
- **PanTrack** gives a second-disease out-of-distribution check with masks, so "hit inside lesion" can be computed unchanged.
- **Overlap check.** autoPET IV longitudinal CT is drawn from the Tübingen resource (Kirchhoff: 285 patients, 670 images). Patients in the 300-patient Sci Data release but not in autoPET IV training may serve as a quasi-external set. Verify the overlap before claiming independence.

### Gaps
- DeepLesion/DLS licence terms were not retrieved.
- PanTrack access and licence were not retrieved.
- LiTS longitudinal follow-ups and other 2024–2026 longitudinal CT lesion datasets were not searched within the tool budget.
