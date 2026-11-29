# Training-free inference-time boosts for open-vocabulary detection and promptable segmentation

Scope: cheap techniques that need no retraining, for an annotation app using OWLv2-base (text and image-exemplar queries), YOLO at 640 px letterbox, YOLOE-11s prompt-free, and SAM 2.1 tiny for box-to-outline. Research date: 2026-11-29. The research hit its 15-tool-call budget, so some questions are only partly answered (see Gaps).

Ranked summary (by impact per cost for this app; reasoning in the Inferences sections):
1. Sliced inference (SAHI) on large photos and aerial images: biggest measured gain for small objects. Cost grows linearly with slice count.
2. Prompt ensembling for OWL text queries (about 7 templates, averaged embeddings): measured +2.8 LVIS AP, +5.5 AP_rare in OWL-ViT. Almost free, because text embeddings can be cached.
3. Averaging several exemplar embeddings for image-conditioned OWL queries: +5 to +6 AP50 (1 to 10 shots) in OWL-ViT.
4. Merging boxes better: GREEDYNMM/IOS for slices, and WBF for ensembles of detectors. WBF beat NMS by 2.2 to 5.4 mAP points on Open Images.
5. Per-model score calibration (temperature, Platt, isotonic) before you fuse models or apply one global threshold.
6. Re-ranking or verifying with a CLIP or SigLIP crop classifier, combined with the detector score. VLM verification is optional and slow, so reserve it for small candidate sets.
7. A larger SAM 2.1 checkpoint (small or base+) for better masks at a modest speed cost.
8. YOLO test-time augmentation (flip plus multi-scale): +1.2 mAP for about 3.6x latency. Lowest value per unit of cost.

## Tiling / sliced inference (SAHI): gains, slice sizes, overlap, merge strategy

### Takeaway
SAHI slicing at inference alone gave +5.1 to +6.8 AP (VisDrone/xView aggregate), and up to +14.5 AP with slice-aided fine-tuning. On xView, full-image inference scored about 2 AP50 and sliced inference scored 15.8 to 20.6. The paper used 640 px slices (VisDrone) and 400 px slices (xView) with 25% overlap. The SAHI library defaults are GREEDYNMM with the IOS metric at 0.5, plus a full-image pass.

### Cited Findings
- SAHI at inference only (no fine-tuning) raised AP by 6.8% (FCOS), 5.1% (VFNet) and 5.3% (TOOD). With slicing-aided fine-tuning the cumulative gains were 12.7%, 13.4% and 14.5%. Datasets: VisDrone and xView. — [SAHI paper, Akyon et al. 2022](https://arxiv.org/abs/2202.06934)
- VisDrone test-dev AP50 for FCOS: full image 25.8 (AP50_s 14.2). SAHI+PO gave 29.0 (AP50_s 18.9). SAHI+full-image+PO gave 31.0 (AP50_s 19.8). With slice fine-tuning the best was 38.5 (AP50_s 25.9). — [SAHI paper HTML, Table 1](https://arxiv.org/html/2202.06934)
- VisDrone, TOOD: full image 29.4 AP50. SAHI+FI+PO gave 34.7. SF+SAHI+FI+PO gave 43.5. VFNet: full image 28.8, SAHI+FI+PO 33.9. — [SAHI paper HTML, Table 1](https://arxiv.org/html/2202.06934)
- xView val: full-image AP50 is only 2.1 to 2.2 for all three detectors. With SF+SAHI+PO it is 17.1 (FCOS), 17.7 (VFNet) and 20.6 (TOOD). AP50_s goes from 0.1 to 0.5 up to 12.2 to 14.9. — [SAHI paper HTML, Table 2](https://arxiv.org/html/2202.06934)
- Adding the full-image pass (FI) to slices mainly helps large objects. For example, TOOD AP50_l on VisDrone is 45.2 with SAHI alone and 53.1 with SAHI+FI. — [SAHI paper HTML, Table 1](https://arxiv.org/html/2202.06934)
- Paper settings: inference slices of 640x640 (VisDrone) and 400x400 (xView), 25% overlap (PO), and merging by NMS at match threshold 0.5. Compute grows roughly linearly with the number of slices while memory stays fixed. No latency numbers are reported. — [SAHI paper HTML](https://arxiv.org/html/2202.06934)
- SAHI library defaults in `get_sliced_prediction`: `postprocess_type="GREEDYNMM"`, `postprocess_match_metric="IOS"` (intersection over smaller area), `postprocess_match_threshold=0.5`, overlap 0.2/0.2, `perform_standard_pred=True` (adds a full-image pass) and `auto_slice_resolution=True`. If the model confidence threshold is below 0.1 and `force_postprocess_type=False`, it switches to NMS with IOU. — [SAHI repo, sahi/predict.py](https://github.com/obss/sahi/blob/main/sahi/predict.py)
- The Ultralytics SAHI guide uses 256x256 slices with 0.2 overlap in its examples. It gives no measured gains and is deprecated in favour of the Ultralytics `tile` argument. — [Ultralytics SAHI guide](https://docs.ultralytics.com/guides/sahi-tiled-inference/)
- Open-vocabulary detectors transfer poorly to aerial imagery. The best detector tested, OWLv2, reached only 27.6% F1 with a 69% false positive rate. — [Do Open-Vocabulary Detectors Transfer to Aerial Imagery? (arXiv 2601.22164)](https://arxiv.org/pdf/2601.22164)

### Inferences
- For 4000x3000 phone photos with YOLO at 640: use 640 px slices with 0.2 to 0.25 overlap, which gives about 8x6 = 48 slices. That is roughly 48x the compute, so batch the slices. A cheaper option is a 2x2 or 3x3 grid of about 1333 to 2000 px tiles, each downscaled to 640, plus a full-image pass. Trigger slicing only when the image's long side is more than about 2x the model input.
- OWLv2-base runs at 960x960, so 960 px slices on a 4000x3000 image need about 5x4 = 20 slices with 0.2 overlap. A 2x2 grid of 2000x1500 tiles plus the full image is a cheaper middle ground: 5 forward passes, and each tile's effective resolution goes up about 2x.
- Merging: keep GREEDYNMM+IOS 0.5 for slice merges. IOS merges a partial box cut at a slice edge into the full box, which NMS-IoU misses. That directly reduces the duplicates you see. Keep the full-image pass on, for large objects.
- Run the per-image threshold calibration on the merged set, not per slice. Slices change the score distribution.
- Slicing raises small-object recall but can raise false positives on aerial images. Pair it with the verification step (re-ranking section).

### Gaps
- No measured SAHI numbers were found for OWLv2/OWL-ViT or YOLO-World/YOLOE specifically. All SAHI paper numbers are for FCOS, VFNet and TOOD.
- No head-to-head of NMS vs NMM vs GREEDYNMM vs WBF for slice merging was found. The paper itself used NMS.
- The research found no latency measurements for SAHI.

## Prompt ensembling for CLIP/OWL text queries; negative/background prompts

### Takeaway
Prompt ensembling gives a large, cheap gain for OWL text queries. In OWL-ViT, removing the 7-template ensemble at inference cost 2.8 LVIS AP and 5.5 AP_rare. CLIP's 80-template ensemble adds about 1.6 to 3.5 points of ImageNet accuracy. Vocabulary adaptation (pruning the query list to classes plausibly in the image) adds +2 to +3.6 AP, but it costs an LLM/VLM pass. The research found no quantified source on negative prompts for OWL.

### Cited Findings
- OWL-ViT ensembles predictions over 7 "best" CLIP prompt templates at evaluation; training uses 80 prompts. Removing the ensemble at inference drops LVIS AP by 2.8 (21.0 to about 18.2) and AP_rare by 5.5 (18.9 to about 13.4) for the R26+B/32 model. — [OWL-ViT paper (Minderer et al. 2022), Table 3](https://arxiv.org/html/2205.06230)
- OWLv2 pseudo-labelling ensembles over 7 prompt templates. At inference OWLv2 is architecturally identical to OWL-ViT. — [OWLv2 paper (Minderer et al. 2023)](https://arxiv.org/html/2306.09683)
- CLIP: ensembling 80 context prompts improves ImageNet zero-shot accuracy by 3.5% over the single default prompt. Prompt engineering plus ensembling improves it by almost 5%. — [CLIP paper (Radford et al. 2021)](https://arxiv.org/pdf/2103.00020)
- For CLIP ViT-B/16, adding "a photo of a {}" raised ImageNet accuracy from 64.18% to 66.92%, and the 80-prompt ensemble raised it to 68.57%. — [Zero-shot prompt weighting paper (arXiv 2302.06235)](https://ar5iv.labs.arxiv.org/html/2302.06235). This is smaller than CLIP's "3.5%" headline, so the gain varies with the model.
- VocAda (training-free vocabulary adaptation, ICIP 2025): a captioner (LLaVA-Next-7B) lists objects, spaCy extracts nouns, and CLIP or Llama3-8B selects matching classes. The detector then scores only that subset. COCO AP50 novel gains: +2.8 (Detic), +3.5 (VLDet), +3.6 (CoDet). Objects365 AP gains: +1.9 and +2.5. The cost is high: 0.115 s/img becomes 5.6 s (CLIP variant) or 10.7 s (LLM variant), and GPU memory goes from 8 GB to 17 or 31 GB. — [VocAda (arXiv 2506.00333)](https://arxiv.org/html/2506.00333v1)
- 2026 training-free work also refines text embeddings or calibrates OVD at test time: RGSE (Grounding DINO-style detectors) and FACTOR (counterfactual test-time adaptation). Gains were not verified in this research. — [RGSE (arXiv 2605.04531)](https://arxiv.org/html/2605.04531v1); [FACTOR (arXiv 2605.03294)](https://arxiv.org/pdf/2605.03294)

### Inferences
- Replace the single "a photo of a {name}" with the mean of L2-normalized embeddings over about 7 templates. Example templates: "a photo of a {}", "a photo of the {}", "a photo of a small {}", "a cropped photo of a {}", "an aerial photo of a {}", "a satellite image of a {}", "a close-up photo of a {}". Re-normalize after averaging. Cache the result per label, so runtime cost is near zero.
- Synonym expansion: add the user's synonyms as extra prompts. Then either average the embeddings or take the max over synonyms per box, and score under the parent label.
- Negative prompts (inferred, not measured): add background classes as extra queries, such as "water", "wave", "road", "shadow", "sky" and "tissue". Drop a box whose highest-scoring query is a background class. This is the standard softmax-over-vocabulary effect that VocAda and ViLD-style pipelines rely on. It targets the "water called boat" failure directly. Validate it on a held-out set, because it can also suppress true positives.
- Domain-specific templates ("an aerial photo of", "a microscopy image of", "an X-ray of") are a cheap way to try for medical and satellite domain transfer, but no numbers were found.

### Gaps
- No quantified results for negative or background prompts with OWL-ViT/OWLv2.
- No measured gains for domain-specific templates on medical or satellite data.

## Multiple exemplar averaging/max for image-guided detection

### Takeaway
Averaging the embeddings of 10 exemplars gave +5.0 AP50 (unseen) and +6.0 AP50 (seen) over 1-shot in OWL-ViT image-conditioned detection on COCO. Embedding selection matters: pick the box embedding that is most different from its neighbours, not simply the best-overlapping one.

### Cited Findings
- OWL-ViT 1-shot image-conditioned detection, COCO AP50: unseen mean 41.8 (prior best AIT 24.3), seen mean 49.1. — [OWL-ViT paper, Table 2](https://arxiv.org/html/2205.06230)
- Averaging embeddings from k=10 query examples raises the unseen mean to 46.8 (+5.0) and the seen mean to 55.1 (+6.0). — [OWL-ViT paper](https://arxiv.org/html/2205.06230)
- Query embedding selection: run the model on the exemplar image and keep predicted boxes with IoU > 0.65 against the exemplar box. Among those, pick the class embedding most dissimilar to the others (argmin of summed pairwise similarity), so the foreground beats the surrounding background. If no box reaches IoU > 0.65 (about 10% of cases), fall back to the text embedding "an image of an object". — [OWL-ViT paper](https://arxiv.org/html/2205.06230)

### Inferences
- Store each user-labelled exemplar's embedding, chosen with the rule above. Use the L2-normalized mean as the query prototype, and keep adding exemplars as the user labels (the gain comes from moving 1 to 10 shots). Sources give no numbers past 10.
- If a class looks very different across exemplars, take the max score over a few cluster centroids (2 or 3 k-means centres) instead of one mean. The mean blurs multimodal classes. This is inferred, not measured.
- Fuse text and image queries: average the normalized text prototype with the image prototype, or take the max of their scores. This is a cheap option and needs validation.
- Use exemplars from the same source image or domain as the target, to help domain transfer.

### Gaps
- No source found with numbers for the number of shots beyond 10, mean vs max aggregation, or T-Rex2-style visual prompts in this research.

## Objectness gating, per-image threshold calibration, cross-detector score calibration, WBF

### Takeaway
Calibrate each model's scores before you fuse models or apply one threshold, and fuse ensembles with WBF rather than NMS. Temperature scaling cut YOLO-World ECE from 6.78% to 2.31% with no significant mAP loss. WBF beat NMS by 2.2 to 5.4 mAP points on Open Images. OWLv2 has an objectness head that can gate class scores.

### Cited Findings
- OWLv2 predicts an objectness score per encoder token. Boxes and class scores are computed for the top-k tokens by objectness during training (k=256 for B/16, k=512 for L/14 and G/14). All tokens are used at inference. — [OWLv2 paper](https://arxiv.org/html/2306.09683)
- ViLD: CLIP scores on crops do not reflect localization quality and favour partial boxes. Combining the CLIP score with detector objectness fixed the top predictions. — [ViLD paper (Gu et al.)](https://arxiv.org/pdf/2104.13921)
- WBF on Open Images (4 RetinaNet models): NMS 0.5442, Soft-NMS 0.5428, WBF 0.5665 (IoU 0.55) and 0.5982 (IoU 0.6). Code: github.com/ZFTurbo/Weighted-Boxes-Fusion. — [WBF paper (Solovyev et al. 2021)](https://arxiv.org/abs/1910.13302v3)
- A secondary summary reports an EfficientDet B6+B7 COCO result of 0.5344 for WBF vs 0.5269 for NMS and 0.5239 for Soft-NMS. These figures were not verified against the paper. — [WBF paper PDF](https://arxiv.org/pdf/1910.13302)
- Temperature scaling on YOLO-World improved ECE (6.78% to 2.31% in one version) without significantly reducing mAP. Some bins were still overconfident. — [ICAIIT 2025 study](https://opendata.uni-halle.de/bitstream/1981185920/121186/1/3-1-ICAIIT_2025_13%281%29.pdf)
- Standard D-ECE scores calibration at a fixed 0.30 confidence threshold, which can artificially favour some detectors. The ECCV 2024 paper proposes LaECE and LRP instead, and tests Platt scaling and isotonic regression as post-hoc detector calibrators. — [Kuzucu et al., ECCV 2024 (arXiv 2405.20459)](https://www.arxiv.org/pdf/2405.20459)

### Inferences
- Gate OWLv2 boxes: final_score = class_score^a x objectness^(1-a), with a about 0.5 to 0.7, or a hard objectness floor. This is inferred from ViLD's finding and from the OWLv2 objectness head; validate a on your data.
- Calibrate each source (OWLv2-text, OWLv2-image, each YOLO, YOLOE) with a one-parameter temperature, or Platt (logistic) on logit(score). Fit it on boxes the user has accepted or rejected. User accept/reject actions give a free, growing labelled set. Do this before WBF or before one global threshold.
- WBF parameters to start with (from the paper's best Open Images setting): `iou_thr=0.55` to `0.6`, `skip_box_thr` around 0.05 to 0.1 on calibrated scores, and per-model weights set from validation AP. WBF averages coordinates weighted by confidence, which reduces duplicates and box jitter between models.
- Keep the existing per-image threshold calibration, but run it after calibration and fusion.

### Gaps
- No numbers found for OWL objectness gating, or for fusing open-vocabulary detectors with closed-set YOLO via WBF.
- Unverified COCO numbers for WBF (secondary source only).

## SAM 2 tiny vs small vs base+ vs large; multimask selection; box+point prompts; refinement

### Takeaway
SAM 2.1 base+ gains +1.7 J&F on SA-V and +1.9 on MOSE over tiny, at 64 vs 91 FPS on an A100. Small gives +1.7 on MOSE for only about 7% less speed, so small is the cheapest upgrade. HQ-SAM-style refinement improved boundary quality (mBIoU 70.4 to 75.3 with GT boxes) on SAM 1.

### Cited Findings
- SAM 2.1 checkpoints (A100, torch 2.5.1, CUDA 12.4) — [SAM 2 repo / model card](https://github.com/facebookresearch/sam2):

  | Model | Params (M) | FPS | SA-V test J&F | MOSE val J&F | LVOS v2 J&F |
  |---|---|---|---|---|---|
  | tiny | 38.9 | 91.2 | 76.5 | 71.8 | 77.3 |
  | small | 46 | 84.8 | 76.6 | 73.5 | 78.3 |
  | base+ | 80.8 | 64.1 | 78.2 | 73.7 | 78.2 |
  | large | 224.4 | 39.5 | 79.5 | 74.6 | 80.6 |

- HQ-SAM adds a learnable output token to the decoder. With GT box prompts it raises mBIoU from 70.4 to 75.3 over SAM, using SAM's single-mask output mode. — [HQ-SAM paper](https://arxiv.org/pdf/2306.01567)
- SAM's IoU head is not trained specifically for the intended objects, so its predicted IoU can pick the wrong mask. SAMRefiner adds a LoRA to the IoU head to improve selection. — [SAMRefiner (arXiv 2502.06756)](https://arxiv.org/pdf/2502.06756)
- HQTrack keeps the refined HQ-SAM mask only if its IoU with the original mask passes a threshold. Without that check, the refined mask sometimes differs completely and hurts results. — [HQTrack (arXiv 2307.13974)](https://arxiv.org/pdf/2307.13974)

### Inferences
- Upgrade to SAM 2.1 small: almost the same speed (85 vs 91 FPS) and +1.7 MOSE J&F. Use base+ if outlines are the product, at about 1.4x tiny's latency.
- Box prompts are rarely ambiguous: use `multimask_output=False` for a box, or take the 3 masks and pick the one with the highest predicted IoU. With a single click, use multimask and select by predicted IoU. Also reject masks that cover less than about 30% of the box or spill much outside it (a cheap sanity check).
- Box+point: add a positive point at the box centre, or at the user's click. Add negative points on mistakes. Iterate by feeding the previous low-res mask logits back in as `mask_input`.
- Cheap refinement: run a second SAM pass with a box tightened to the first mask's bounding box. Accept the result only if IoU with the first mask is above about 0.7 (HQTrack-style guard). Apply small morphological open/close and polygon simplification before export.

### Gaps
- The research found no image-level (SA-1B / 23-dataset) mIoU per SAM 2.1 size. The model card lists only video J&F.
- No measured gain found for box+point vs box-only prompts in SAM 2.

## Re-ranking / verification with CLIP/SigLIP crops or a VLM

### Takeaway
Crop re-scoring with a strong image-text model can lift the precision of open-vocabulary detectors. Fuse it with the detector or objectness score; never replace that score, because crop scores ignore localization. VLM verification is expensive: VocAda's VLM/LLM step added 5 to 10 s per image. Use it only on low-confidence or contested boxes.

### Cited Findings
- ViLD: the quality of the open-vocabulary classifier on crops sets the ceiling. CLIP on crops gave low box AP, and ALIGN on crops raised AP substantially. CLIP scores favour partial boxes, so fusing them with objectness was needed. — [ViLD paper](https://arxiv.org/pdf/2104.13921)
- Expanding crops by 1.5x and ensembling the 1x and 1.5x crop embeddings helped region classification, because tight crops lose context. — [What Makes Good Open-Vocabulary Detector (arXiv 2309.00227)](https://arxiv.org/pdf/2309.00227)
- DetRefiner (2026) runs a base OVD at threshold 0, refines all candidate boxes in one pass, and reports about +10.1 AP on rare/unseen categories. Its classifier backbone was not verified. — [DetRefiner (arXiv 2605.10190)](https://arxiv.org/pdf/2605.10190)
- SigLIP beat CLIP on accuracy in a fine-grained (bird) recognition benchmark. — [VR-RAG (arXiv 2505.05635)](https://arxiv.org/html/2505.05635v1)
- OWLv2 on aerial images: 27.6% F1 and a 69% false positive rate. — [arXiv 2601.22164](https://arxiv.org/pdf/2601.22164)
- SegEarth-OV3 uses SAM 3's presence score to filter out categories absent from the scene, reducing false positives in remote sensing. — [SegEarth-OV3 (arXiv 2512.08730)](https://arxiv.org/html/2512.08730v1)
- Some LVLMs failed to follow complex open-vocabulary detection instructions in remote sensing. — [InstructSAM (arXiv 2505.15818)](https://arxiv.org/pdf/2505.15818)
- A VLM/LLM vocabulary step cost 5.6 to 10.7 s per image and 17 to 31 GB on a V100, against 0.115 s for the detector alone. — [VocAda](https://arxiv.org/html/2506.00333v1)

### Inferences
- Pipeline: take the detector's top-N boxes (for example N ≤ 100). Make crops at 1.0x and 1.5x context and batch them through SigLIP or CLIP. Score each crop against the user vocabulary plus background prompts ("water", "sky", "ground", "background").
  - final = sqrt(det_score_calibrated x crop_prob)
  - Reject the box if a background prompt wins.
  - Rename the box if another user class wins by a margin, for example more than 0.2 prob.
- Cost is one batched image-encoder pass over N crops. That is roughly milliseconds to tens of milliseconds on GPU for N=100 at 224 px. This is inferred, not measured here.
- Use VLM verification (Qwen2.5-VL, Florence-2, Molmo) as an optional "verify" button, or only for boxes in a gray band of calibrated scores (for example 0.3 to 0.6). Do not run it on every box, because of seconds-per-image latency and the reported instruction-following failures.
- Image-level presence check: before box-level scoring, ask a cheap classifier or a VLM whether class X is in the image at all (SegEarth-OV3-style presence filtering). It cuts whole-image false-positive classes such as "boat" in a water-only tile.

### Gaps
- No direct quantified CLIP-vs-SigLIP crop re-ranking AP comparison on detection benchmarks was found.
- No measured precision gain or latency found for Qwen2.5-VL, Florence-2 or Molmo used as box verifiers.

## Test-time augmentation (flip, multi-scale)

### Takeaway
YOLO TTA (left-right flip plus 3 scales) gave +1.2 mAP50-95 and +1.5 mAR on COCO for about 3.6x latency. This is the worst value per unit of cost on the list, so offer it as an opt-in "high quality" mode.

### Cited Findings
- YOLOv5x on COCO val2017: no TTA at 640 px gave mAP50-95 0.504, mAP50 0.688 and mAR@100 0.681. TTA at 832 px gave 0.516, 0.701 and 0.696. Inference time went from 22.4 ms to 80.6 ms. TTA flips each image left-right, runs 3 resolutions, and merges before NMS. Typical cost is 2 to 3x. — [Ultralytics YOLOv5 TTA tutorial](https://docs.ultralytics.com/yolov5/tutorials/test_time_augmentation/)

### Inferences
- For annotation, slicing helps small objects more than multi-scale TTA does on large images. Use hflip-only TTA (2x cost) fused with WBF as the cheap variant, and flip plus multi-scale only on request.
- For OWLv2, a flip-TTA pass also doubles cost. No gain numbers were found.

### Gaps
- Ultralytics' TTA page for current YOLO11 returned 404. No YOLO11 or YOLOE TTA numbers found.
- No TTA numbers found for OWL-ViT/OWLv2 or for SAM 2.
