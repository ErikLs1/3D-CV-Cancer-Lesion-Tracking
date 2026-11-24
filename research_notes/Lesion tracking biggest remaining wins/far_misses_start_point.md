# Far misses and start-point headroom: recovering lesions whose start is more than 10 mm off (click + two CTs only)

Scope note: project numbers below come from the task brief (project context, 2026-11-24), not from web sources, and are marked "(project brief)". Everything else has a web source. Several key papers could only be read in part (PDF too large or HTML cut off). Those limits are listed under Gaps.

Headroom arithmetic (inference from project-brief numbers): CV hit is 88.9% of 1953, so about 1736 hits. The 202 far-start lesions hit at 53%, about 107 hits. That leaves about 1629 hits on 1751 near-start lesions, roughly 93%. **If every far start became a near start, CV would gain about 81 hits, around +4 pts.** That is the ceiling for start-point work. The multi-start oracle (+1.4 pts more lesions within 10 mm, about 27 lesions) with a perfect selector would give about 27 x (0.93 - 0.53), roughly 11 hits or about +0.5 pts. Any new candidate source has to beat that by producing errors that are *uncorrelated* with uniGradICON's and that come with a usable confidence.

## Q1. Registration-free point lookup (SAM / SAM++ / UAE, anatomix, 3D DINO, VoxCor): how good on large displacement, and can its confidence override registration?

### Takeaway
On the only lesion-tracking benchmark with numbers (DeepLesion DLS), SAM++ reaches 84-89% CPM@10mm against 72% for DEEDS and 48% for affine. The current pipeline is already at about 90% within 10 mm on CV, so a SAM-family model is unlikely to beat it as a replacement. Its value would be as an independent second candidate, gated by forward-backward (cycle) consistency. Nobody has published how well that gating works on longitudinal whole-body CT, so it has to be measured on the 202 far-start lesions.

### Cited Findings
- Table I of the SAM++ paper on the DLS lesion-tracking test set:

  | Method | CPM@10mm | CPM@radius | MED |
  |---|---|---|---|
  | SAM++ | 84.06 / 89.27 | 93.02 / 96.77 | 5.4±5.7 mm |
  | SAM | 81.87 / 86.14 | 91.56 / 95.41 | 6.2±6.9 mm |
  | DLT | 78.85 | 86.88 | 7.0±8.9 mm |
  | DEEDS registration | 71.88 | 85.52 | 7.4±8.1 mm |
  | VoxelMorph | 49.90 | 65.59 | 10.9±10.9 mm |
  | Affine | 48.33 | 65.21 | 11.2±9.9 mm |

  The two values in some cells come from two different evaluation codes (DLT vs TLT) — [SAMv2/SAM++ arXiv 2311.15111](https://arxiv.org/html/2311.15111v2)
- SAM++ inference is "fixed-point matching". It iterates forward-backward nearest-neighbour matching from a 5x5x5 cube of points around the template, keeps the points that come back to themselves, fits an affine to those pairs, and maps the click through it. The paper reports no explicit confidence score but describes forward-backward consistency as a sign of a reliable match. It names nearest-neighbour matching as unreliable when the target's appearance changes a lot — [arXiv 2311.15111](https://arxiv.org/html/2311.15111v2)
- The original SAM reports 91% accuracy on whole-body follow-up lesion matching in CT — [SAM, arXiv 2012.02383](https://arxiv.org/pdf/2012.02383); [PubMed](https://pubmed.ncbi.nlm.nih.gov/35442886/)
- UAE (SAMv2, MedIA 2025) extends SAM with semantic and cross-modality embeddings and reports lesion tracking on DLS. I could not read its exact numbers — [UAE, MedIA](https://www.sciencedirect.com/science/article/abs/pii/S1361841525001094)
- The GitHub repo releases weights on ModelScope under the MIT licence:
  - SAM.pth, trained on NIH Lymphnode, chest-abdomen-pelvis CT.
  - SAMv2_iter_20000.pth (UAE-S), trained on NIH LN + TotalSegmentator, head-neck to pelvis CT.
  - CrossSAM (CT-MR).

  Demos include `demo_semantic_stable_points.py` (structural inference, described as "slower but more accurate"). Inputs must be in LPS+ orientation. The stack is old: PyTorch 1.9, mmcv 1.4.7, mmdet 2.20. The README gives no lesion-tracking numbers — [GitHub SAM-v2](https://github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2)
- DLT (CVPR 2021): 7 mm mean centre error and 89% matching accuracy on 480 DLS lesion pairs. Its large cross-correlation kernel encodes global context — [DLT CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Cai_Deep_Lesion_Tracker_Monitoring_Lesions_in_4D_Longitudinal_Imaging_Studies_CVPR_2021_paper.pdf); [TLT, MICCAI 2022](https://zrongguo.github.io/files/2022_MICCAI_Transformer%20Lesion%20Tracker.pdf)
- anatomix is a 3D feature extractor trained only on synthetic volumes built from randomly deformed label templates, with no real images. Code and weights are at neel-dey/anatomix — [anatomix arXiv 2411.02372](https://arxiv.org/html/2411.02372v2)
- VoxCor (2026, Tombak/Erdil/Konukoglu, code github.com/guneytombak/VoxCor) is a training-free triplanar ViT feature for voxel correspondence. In its comparison, MIND- and anatomix-based descriptors often gave broad or displaced high-similarity regions, while DINOv3 PCA3D and WPLS gave compact maps centred on the right structure. I only saw this in a search snippet and could not read the full numbers — [VoxCor arXiv 2605.13798](https://arxiv.org/pdf/2605.13798)
- Kats and Heinrich (2026) pretrain a PRIMUS ViT with DINOv2/iBOT/KoLeo on 1228 TotalSegmentator CTs and 1000 NAKO MRIs, then feed the PCA features to ConvexAdam with no fine-tuning. On Learn2Reg AbdomenCTCT (inter-patient) the Dice scores are:
  - this method 39.76
  - MIND 37.08
  - TotalRegistrator 36.2
  - DINOv2 34.73
  - uniGradICON 34.1
  - initial 25.31

  It needs about 5 GB VRAM against about 35 GB for DINOv2. No TRE or keypoint error is reported. Code and weights are at github.com/EytanKats/med_ssl_3d — [arXiv 2603.14086](https://arxiv.org/html/2603.14086v1)

### Inferences
- The DLS benchmark is chest/abdomen DeepLesion data with RECIST-based centres. autoPET IV is whole-body melanoma with many small nodes and subcutaneous lesions, so the numbers do not transfer directly. Still, SAM++'s 84-89% within 10 mm is not better than the current ~90% CV. **A SAM-family model should not replace uniGradICON. It could only be a second candidate.**
- What matters is whether UAE is right on the cases where uniGradICON is wrong. Registration and embedding lookup fail for different reasons: registration fails on local mismatch and fold-over, nearest-neighbour lookup fails on repeated or symmetric structures. That makes partly uncorrelated errors plausible. The earlier affine/organ-box multi-start probably failed because its candidates were too correlated with the main start (oracle only +1.4 pts).
- A cheap first test (inference, not measured):
  1. Run UAE-S with stable-point matching per click on the 202 far-start CV lesions and on a random sample of near-start lesions.
  2. Report the fraction of far starts where UAE lands within 10 mm, and the oracle best-of-two.
  3. Compute the forward-backward distance (BL→FU→BL residual of the click).
  4. Check whether "cycle residual < t AND UAE–uniGradICON disagreement > 10 mm" picks out the cases where UAE is right.
- Rough size: if UAE is within 10 mm on about 40% of far starts and a gate picks half of them with about 80% precision, about 40 lesions move into the near-start regime. At about 0.93 vs 0.53 hit, that is about +16 hits, around +0.8 pts CV. This is an estimate and needs verification.
- For the newer dense features (DINO-PRIMUS, VoxCor's DINOv3), the same forward-backward test applies. The VoxCor snippet suggests DINOv3-style features give sharper similarity peaks than anatomix, and sharper peaks make a better confidence signal. The Kats and Heinrich model was trained on TotalSegmentator CT, which is closest to this project's domain, and has released code.

### Gaps
- I could not get UAE's own DLS numbers or any SAM/UAE result on autoPET or other whole-body longitudinal melanoma CT. The MedIA article is paywalled and the arXiv PDF was too large to fetch.
- I could not get VoxCor's quantitative landmark errors (PDF content not extractable).
- I found no published precision/recall for forward-backward consistency as an override gate in medical point matching.
- I found no paper evaluating CT-FM, VoCo or other CT foundation features on point correspondence.

## Q2. Uncertainty and failure detection for learned registration: can it flag the ~10% far starts?

### Takeaway
Perturbation-based uncertainty for uniGradICON (Tian, Hu, Iglesias 2025) correlates only moderately with error: r about 0.43-0.78 in the one case with reported numbers. It reports no failure-detection AUROC, and its code is not released. **It is unproven as a far-start flag.** The team can build the same signal cheaply from existing machinery: perturb the cube or initialisation, look at the spread of the mapped click, then check AUROC for "start >10 mm" on CV.

### Cited Findings
- Tian et al. 2025 (arXiv 2509.23355) is a test-time, model-agnostic uncertainty method that needs no retraining. It applies N=50 perturbations per type:
  - translation of ±1% of the image size
  - shear ±0.02
  - scale 0.9-1.1
  - B-spline deformation, ±12.5 px on a 10 px grid

  The variance splits into an intrinsic spread and a "bias jitter" term. The backbones are uniGradICON and SynthMorph. The text reports Pearson/Spearman correlations, AURC and nAURC, and **no AUROC-style failure detection** — [arXiv 2509.23355](https://arxiv.org/html/2509.23355v1)
- Reported uniGradICON numbers in the text (single brain case):
  - translation-based uncertainty: r = 0.71-0.78 and ρ = 0.49-0.50 under translation, affine and real ground truth
  - under deformation: r = 0.43, ρ = 0.48
  - nAURC 0.29-0.47

  Abdomen and lung results are only qualitative or in figures. Runtime is about 0.2 s for translation and 12-28 s for shear, scale and deform with 50 samples on an RTX 4500 Ada. Code will be released "upon acceptance". The stated limitation is that linear perturbations capture local nonlinear errors poorly — [arXiv 2509.23355](https://arxiv.org/html/2509.23355v1)
- A Siemens/FAU 2026 preprint on lesion matching turns local deformation-field Jacobian magnitude into a confidence score averaged over a dilated lesion mask, and adds a zero-mean NCC appearance term. This gives a per-lesion "trust" score. The paper also notes that registration-based pipelines are sensitive to local warp errors — [arXiv 2602.09933](https://arxiv.org/html/2602.09933v1)
- Radboudumc (2025, Tübingen melanoma longitudinal CT, 300 scan pairs): the registration-propagated centre error distribution has a long tail with a non-trivial share above 10 mm. In a controlled shift test, correct correspondence fell below 50% at a 10 mm offset and nearly vanished past 25 mm. Segmentation held up to about 20 mm shift — [arXiv 2507.19230](https://arxiv.org/html/2507.19230v1)

### Inferences
- The Radboudumc curve (below 50% correct by 10 mm) matches this project's 53% hit for starts beyond 10 mm. **The far-start tail is a general property of registration-propagated prompts, not a bug specific to this pipeline.**
- Translation-perturbation uncertainty costs about 0.2 s and had the strongest correlation reported. It also maps directly onto the current setup:
  - Shift the uniGradICON cube centre by about ±8-16 mm in 6-8 directions.
  - Compute the spread (or maximum pairwise distance) of the mapped click.
  - Combine that with GradICON inverse-consistency error at the click (map forward, then back) and the post-IO similarity loss inside the cube.

  This is not the failed "multi-start candidates" idea in new clothes, because the spread is used only as a gate or as an extra input, not as a candidate. Two uses:
  1. Widen the FU crop or search when the spread is high.
  2. Feed the spread as a scalar or channel to the head, so the head learns to trust the distance-to-start channel less.
- What decides usefulness is the AUROC for "start >10 mm" on the 1953 CV lesions. If the prevalence is 10% and the flag reaches 50% precision at 50% recall, about 100 lesions get flagged and about 50 of them are true far starts. That only pays off if the action taken on flagged lesions (wider search, UAE override) recovers far more than it breaks on the about 50 near-start lesions it flags wrongly. That is a measurement to make, not something the literature answers.

### Gaps
- I found no published AUROC for uniGradICON failure detection, and no lesion-level or whole-body CT evaluation of the Tian method.
- I found no paper reporting GradICON inverse-consistency error as a predictor of point error. It is plausible, but there is no evidence for it.

## Q3. Widening the search when detector candidates exist: lessons from global re-detection trackers

### Takeaway
Long-term trackers use a local tracker plus global re-detection, triggered only when local confidence collapses. Their main failure mode is drifting onto distractors, and the best fixes model the distractors explicitly (KeepTrack). That matches the project's own results: snapping to blobs and constellation matching with real detector blobs hurt (-7.5 pts), and 56 misses landed in another lesion. **A wider search is only worth trying when gated by a start-confidence signal (Q2) and when distractor lesions are scored jointly, not one at a time.**

### Cited Findings
- Long-term trackers split into pseudo long-term (LT0) and re-detecting (LT1) types. Re-detecting trackers such as LTMU are prone to drift to distractors because of appearance confusion. In most LT1 designs, the local tracker's own prediction alone decides whether to switch from local tracking to global re-detection — [DMTrack, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_Distractor-Aware_Fast_Tracking_via_Dynamic_Convolutions_and_MOT_Philosophy_CVPR_2021_paper.pdf); [arXiv 2104.12041](https://arxiv.org/pdf/2104.12041.pdf)
- GlobalTrack searches the whole image every frame with no temporal-consistency assumption. That avoids error accumulation but gives it no explicit way to separate similar objects — [GlobalTrack AAAI 2020](https://ojs.aaai.org/index.php/AAAI/article/view/6758); [arXiv 1912.08531](https://arxiv.org/abs/1912.08531v1)
- DMTrack adds a re-ID embedding to global re-detection for association across frames. Liu et al. 2023 build distractor tracklets with a Kalman filter and Hungarian assignment, so the tracker does not relocate onto the wrong object after losing the target — [DMTrack](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_Distractor-Aware_Fast_Tracking_via_Dynamic_Convolutions_and_MOT_Philosophy_CVPR_2021_paper.pdf); [Liu et al. 2023](https://eld.bl.uk/catalog/100180189126_0x000001)
- KeepTrack (ICCV 2021) uses a learned association network to propagate the identities of all target candidates, distractors included, between frames. It is trained with partial annotation plus self-supervision and reaches 67.1% AUC on LaSOT, +5.8% absolute on OxUvA long-term. Code is in visionml/pytracking — [KeepTrack arXiv 2103.16556](https://arxiv.org/abs/2103.16556v2); [CVF](https://openaccess.thecvf.com/content/ICCV2021/papers/Mayer_Learning_Target_Candidate_Association_To_Keep_Track_of_What_Not_ICCV_2021_paper.pdf); [paperswithcode](https://astro.paperswithcode.com/paper/learning-target-candidate-association-to-keep)
- DLT reports 7 mm mean error and 89% matching on DLS while running 14x faster than a leading registration on whole CT — [DLT arXiv 2012.04872](https://arxiv.org/abs/2012.04872v2)

### Inferences
- The project's -7.5 pt constellation result is the classic LT1 distractor failure: the detector's blobs include other lesions and false positives, and the matching cannot separate them. The tracker literature has two fixes:
  1. **Gate global search with a reliable local-failure signal.** For this project that signal is the start-confidence from Q2.
  2. **Association that models the distractors.** In lesion terms, KeepTrack's idea maps to scoring every detector blob in BL *and* FU at once: run the detector on the BL scan as well, then solve one assignment (Hungarian or optimal transport) over BL blobs ↔ FU blobs, with the clicked BL blob constrained, rather than picking the best FU blob for the clicked lesion alone. This is "constellation matching" again but meaningfully different: a one-to-one global assignment with costs from appearance, embedding (UAE) similarity and registration displacement, instead of matching geometric patterns. The Siemens UOT matcher (Q2) is a published instance of that kind of global assignment for lesions.
- Expected size is small to moderate. The constellation oracle with true masks was only +2.7 pts, which caps any blob-based assignment. With a real detector, a realistic outcome is perhaps +0.5 to +1.5 pts, and only if it is gated so it never touches confident near starts. This is an inference.

### Gaps
- I found no medical-imaging paper that applies long-term-tracking-style gated re-detection to CT lesions with numbers.
- I could not verify LTMU or SiamRCNN numbers for distractor-induced failure rates.

## Q4. Lesion-aware or pathology-robust registration (TotalRegistrator, anatomix + FireANTs, tumour masking): fewer large errors?

### Takeaway
Two recent whole-body methods with code are relevant:
- **TotalRegistrator**: trained on 695 longitudinal oncology CT pairs, with region-specific blocks.
- **Dey & Dalca 2026**: anatomix features + TotalSegmentator labels + FireANTs, with lesion-wise volume preservation, ranked first on Learn2Reg 2026 PSMAReg.

Neither reports lesion-centre error tails, so whether they shrink the >10 mm tail is untested. They are the best candidates for an *independent second start* whose errors may be uncorrelated with uniGradICON's.

### Cited Findings
- TotalRegistrator (arXiv 2508.04450) is a UNet with affine, bone, thorax, abdomen and whole-body blocks, trained on 695 paired whole-body (thorax-abdomen-pelvis) longitudinal CTs. It beats baselines on multi-organ abdominal registration with a slight drop on lungs. The whole-body block alone gives "moderate" performance (81.7% intra, 62.2% inter). Code is at DIAGNijmegen/oncology_image_registration. No lesion-level evaluation was found — [TotalRegistrator](https://arxiv.org/html/2508.04450v1)
- Dey & Dalca, "Registration is a Representation Problem: Solving Whole-Body PET/CT Registration" (arXiv 2610.18804):
  - Two-stage FireANTs registration on multi-channel anatomix features, then refinement with feature and segmentation losses that use off-the-shelf organ labels.
  - Adds component-wise lesion volume preservation to avoid non-biological tumour volume change.
  - Needs no task-specific training. First place on the Learn2Reg 2026 PSMAReg leaderboard.
  - The project page is neeldey.com/reps-for-reg. I could not read numbers from the abstract page.

  — [arXiv 2610.18804](https://arxiv.org/abs/2610.18804)
- Masking the tumour out of the nonlinear step (brain, arXiv 2505.17715) keeps the Jacobian near neutral in healthy tissue. The argument is that intensity change inside a growing tumour otherwise gets read as tissue displacement — [arXiv 2505.17715](https://arxiv.org/pdf/2505.17715)
- Treatment-aware registration for breast DCE-MRI argues that abnormal-to-changed tissue cannot rely on intensity similarity and avoids deforming the tumour — [arXiv 2401.09336](https://www.arxiv.org/pdf/2401.09336)
- In ConvexAdam with DINO-PRIMUS features, uniGradICON gets AbdomenCTCT Dice 34.1 vs 39.76 for the feature-based method. Those uniGradICON and TotalRegistrator values are out-of-domain numbers copied from the original papers — [arXiv 2603.14086](https://arxiv.org/html/2603.14086v1)
- The autoPET IV first-place longitudinal entry (LongiSeg, DKFZ):
  - Uses uniGradICON to propagate the BL centre in its general pipeline. On autoPET IV it used the challenge's provided propagated centres.
  - Trains with a 50/50 mix of ground-truth-mask points and registration-derived points that may fall outside the lesion. Training only on perfect centres dropped val DSC to 45.8, against 58.5 for the full model.
  - Test scores (DSC / NSD / lesion detection rate):

    | Setting | Method | DSC | NSD | LDR |
    |---|---|---|---|---|
    | Automatic | LongiSeg | 60.7 | 69.5 | 77.7 |
    | Automatic | LesionLocator | 44.1 | 51.7 | 61.1 |
    | Verified (clinician-corrected point) | LongiSeg | 73.7 | 84.0 | 95.5 |

  - The paper does not quantify performance at large displacement.

  — [arXiv 2605.23118](https://arxiv.org/html/2605.23118v1); [MICCAI 2026](https://papers.miccai.org/miccai-2026/0364-Paper3814.html)
- The DKFZ promptable longitudinal segmentation entry used the provided propagated centres with ±4-voxel jitter and did not analyse registration quality — [arXiv 2509.00613](https://arxiv.org/html/2509.00613)

### Inferences
- The automatic-vs-verified gap for LongiSeg (LDR 77.7 → 95.5) shows that start-point quality is the dominant error source for the leading challenge method too. Their automatic LDR of 77.7% is close to this project's "start alone ~77% hit", though the metrics are not identical. This project's 81.9% test hit is in the same range as their automatic setting. **No published method demonstrates a fix for the far-start tail. The top challenge entry hands the problem to a clinician.**
- **Most promising new start candidate: Dey & Dalca's anatomix + TotalSegmentator-label FireANTs pipeline.**
  - It is whole-body, training-free and lesion-aware.
  - It uses organ labels, which this pipeline already computes.
  - It matches errors differently from uniGradICON (features plus label loss instead of a learned intensity network), so its errors are more likely to be uncorrelated.

  Run it per patient as a whole-body field, map the clicks, and measure the >10 mm rate and the oracle best-of-two against uniGradICON on the far-start lesions. TotalRegistrator is the second option: its weights come from oncology longitudinal pairs, and it is cheap at inference.
- Lesion masking during uniGradICON IO is impossible as such because no masks exist at use time. A proxy is to down-weight the similarity loss inside the BL click neighbourhood and inside v3-detector FU blobs, which would cut the pull from growing or shrinking lesions. No published evidence supports it for CT, so it is speculative.
- These will not fix lymph-node-chain or "landed in another lesion" cases, which are matching ambiguities rather than deformation errors. That is Q3's job.

### Gaps
- I found no lesion-centre TRE tails (share of errors >10 mm) for TotalRegistrator, the Dey & Dalca method or uniGradICON on whole-body oncology CT.
- I found no organ-specific (liver, lymph node, soft tissue) large-error breakdown in any of these papers. I found no LungGradICON-type organ-specific results for liver or nodes.
- I could not read the full PSMAReg leaderboard metrics.

## Q5. Per-lesion vs grouped registration cubes: does cube size or field of view matter for local learned registration?

### Takeaway
I found no published study on how ROI cube size or field of view affects uniGradICON or instance-optimisation accuracy. This has to be measured in-house. The current grouping (40 mm, cube centred on the mean of TRUE BL centres) also uses ground-truth information that is not available at use time.

### Cited Findings
- uniGradICON reports state-of-the-art or near-SOTA accuracy without retraining, and treats instance optimisation mainly as the way to generalise to new modalities. The search found no cropping or FOV analysis — [uniGradICON arXiv 2403.05780](https://arxiv.org/html/2403.05780v1); [GitHub uncbiag/uniGradICON](https://github.com/uncbiag/uniGradICON)
- Follow-up work on gradient projection for instance optimisation builds on a fine-tuned uniGradICON, but gives no evidence on cropping — [arXiv 2410.15767](https://export.arxiv.org/pdf/2410.15767)
- TotalRegistrator found that region-specific blocks (thorax, abdomen) beat a single whole-body block on some organs. That is indirect evidence that region-restricted modelling helps — [TotalRegistrator](https://arxiv.org/html/2508.04450v1)

### Inferences
- The grouped cube's centre uses true BL centres of other lesions. At use time only one click exists. **Re-run CV with share_mm = 0 (cube centred on the click) before any other start-point work**, because the true deployment baseline may be worse than 90% within 10 mm. Any gain or loss there is a "free" correction to the headline numbers.
- A cheap way to make the start more robust and get a confidence at the same time is to register per click at two or three cube sizes (for example 64/96/128 mm). The spread of the mapped click across sizes is itself a perturbation-uncertainty signal in the spirit of Tian et al. (Q2). This is an inference; nothing published supports it.

### Gaps
- No literature found on cube size or FOV effects for learned local registration accuracy. Unknown whether bigger cubes help (more context against sliding and local ambiguity) or hurt (more competing deformation and fewer effective IO iterations per mm).
