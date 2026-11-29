# Open-vocabulary and visual-prompt detectors vs OWLv2-base (state as of Nov 2026)

Baseline being replaced: google/owlv2-base-patch16-ensemble (OWLv2 B/16) used for (a) one-exemplar "find alike", (b) text "find by name", (c) ~100-name vocabulary scoring. Research done 2026-11-29 with 16 tool calls; some candidates (Florence-2, Molmo/PaliGemma 2, YOLO-World v2 exact numbers, APE license, Rex-Omni license) could not be verified within budget and are listed under Gaps.

## Q1. Zero-shot benchmark numbers (LVIS, ODinW, COCO) for the candidates

### Takeaway
On every published like-for-like table, SAM 3 (Meta, Nov 2025; SAM 3.1 Mar 2026) beats OWLv2 by a wide margin on LVIS, ODinW-13, SA-Co and COCO, and it is open-weight. Among pure detectors with open weights, LLMDet-L (LVIS minival AP 51.1) and MM-Grounding-DINO-T (41.4) beat OWLv2-B/16 on LVIS. YOLOE-26 (l/x: 37.8/40.6 AP LVIS minival text) is roughly on par with OWLv2-B/16 but is far faster and already in the stack. DINO-X Pro is strongest on LVIS (59.7 minival) but is API-only.

### Cited Findings
**OWLv2 (baseline)**
- OWL-ST (OWLv2) CLIP B/16 self-training only: ODinW13 48.8, LVIS val AP 27.0, APr 29.6. B/16 ST+FT (fine-tuned on LVIS-base): ODinW13 48.6, LVIS AP 41.8, APr 36.2. L/14 ST: ODinW13 53.0, AP 33.5, APr 34.9. L/14 ST+FT: ODinW13 50.1, AP 49.4, APr 44.6. — [OWLv2 paper, Table 1](https://arxiv.org/html/2306.09683v3)
- The "ensemble" checkpoint is a weight average of self-trained and fine-tuned weights (FT weight 0.4); paper reports ensemble (L/14) ODinW13 mean 56.3, and the table excerpt read did not give ensemble LVIS AP. — [OWLv2 paper, Table A4](https://arxiv.org/html/2306.09683v3)
- Largest OWLv2 (ViT-G/14) reaches 47.2 LVIS APr. — [OWLv2 paper](https://arxiv.org/pdf/2306.09683v3.pdf)
- SAM 3 paper flags OWLv2 as "partially trained on LVIS" (LVIS numbers are not strictly zero-shot). — [SAM 3 repo](https://github.com/facebookresearch/sam3)

**SAM 3 (facebookresearch/sam3)**
- SAM 3 Table 1 (image concept segmentation): SAM 3 LVIS cgF1 37.2 / mask AP 48.5; SA-Co Gold/Silver/Bronze cgF1 54.1/49.6/42.6; COCO box AP 56.4; COCO-O APo 55.7. OWLv2: LVIS cgF1 20.1; SA-Co Gold 17.3; COCO 38.2; COCO-O 42.4. DINO-X: LVIS AP 38.5 (mask); SA-Co Gold 21.3 (via API); COCO 56.0. Grounding DINO-T: LVIS cgF1 14.7; SA-Co Gold 3.3; COCO 45.7. LLMDet-L: LVIS cgF1 35.1 / AP 36.3; SA-Co Gold 6.5; COCO 55.6. APE-D (partially LVIS-trained): LVIS AP 53.0; COCO 58.3. — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2) (note: HTML table headers were garbled in extraction; column mapping inferred from value counts, verify against PDF)
- The GitHub README table for OWLv2* row shows 29.3, 43.4, 24.6, ... which conflicts with the paper's 20.1/17.3 values for OWLv2 — likely different OWLv2 variant (README may use OWLv2-L) or a different table version. — [SAM 3 repo](https://github.com/facebookresearch/sam3) vs [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)
- Paper v2 abstract states zero-shot LVIS mask AP 48.8 vs prior best 38.5. — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)
- ODinW-13 zero-shot AP / 10-shot AP: SAM 3 61.0 / 71.8; Grounding DINO-T 49.7 / –; Grounding DINO 1.5 Pro 58.7 / 67.9. RF100-VL: SAM 3 15.2 / 36.5; gDino-T 15.7 / 33.7. — [SAM 3 paper v2, Table 2](https://arxiv.org/html/2511.16719v2)
- Counting: SAM 3 CountBench MAE 0.12 / Acc 93.8; PixMo-Count MAE 0.21 / Acc 86.2 (Molmo-72B 0.27/92.4 and 0.17/88.8). — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)

**LLMDet (Grounding-DINO-based, LLM caption supervision)**
- LVIS minival AP: Swin-T 44.7, Swin-B 48.3, Swin-L 51.1 (52.4 with chunk size 80). Gains over baseline +3.3/+3.8/+14.3 AP and +3.1/+3.3/+17.0 APr. — [LLMDet paper](https://arxiv.org/html/2501.18954v1); [HF model card](https://huggingface.co/fushh7/LLMDet); [iSEE-Laboratory/llmdet_large](https://huggingface.co/iSEE-Laboratory/llmdet_large/blob/main/README.md)
- Follow-up VL-SAM-v3 (built on LLMDet) reports 47.7 minival / 38.1 val (Swin-T), 53.4 / 43.5 (Swin-L). — [VL-SAM-v3](https://arxiv.org/pdf/2605.03456)

**MM-Grounding-DINO**
- Tiny (O365+GoldG+GRIT+V3Det) LVIS minival AP 41.4, val 31.9; zero-shot COCO 50.6. — [HF Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino); [paper](https://arxiv.org/html/2401.02361v2)
- ODinW13 +1.9 / ODinW35 +5.7 AP over Grounding DINO (third-party summary, unverified in paper). — [alphaXiv overview](https://www.alphaxiv.org/overview/2401.02361)

**YOLOE (THU-MIG / Ultralytics), LVIS minival zero-shot, text / visual prompt (Non-E2E protocol)**
- YOLOE-26n 24.7/21.9; 26s 30.8/28.6; 26m 35.4/33.9; 26l 37.8/36.3; 26x 40.6/38.5 (APr 37.4/35.3). YOLOE-11s 27.5/26.3 (APr 21.4/22.5); 11m 33.0/31.4; 11l 35.2/33.7. YOLOE-v8l 35.9/34.2. Params 26s 10.7M, 26l 25.5M, 26x 55.2M (detection config). — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- End-to-end (NMS-free) head trails Non-E2E by up to 1.1 AP (text) and 2.6 AP (visual). — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- YOLOE-26x 40.6 AP is +6.2 over DetCLIP-T. — [YOLOE-26 paper](https://arxiv.org/html/2602.00168)
- YOLOE-v8s beats YOLO-Worldv2-S by 3.5 AP on LVIS at 1/3 training cost, 1.4x speed. — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe); [YOLOE paper](https://arxiv.org/html/2503.07465v2)

**DINO-X (IDEA)**
- DINO-X Pro: LVIS minival 59.7 AP (rare 63.3), LVIS val 52.4 (rare 56.5). — [DINO-X paper](https://arxiv.org/html/2411.14347v2); [DINO-X API repo](https://github.com/idea-research/dino-x-api)

**Rex-Omni (IDEA, 3B MLLM, CVPR 2026)**
- Detects via next-point prediction; competitive F1 on LVIS long-tail and SOTA mean-IoU metric (MLLM-style F1 evaluation, not standard AP). — [Rex-Omni paper](https://arxiv.org/html/2510.12798v1); [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Jiang_Detect_Anything_via_Next_Point_Prediction_CVPR_2026_paper.pdf)

### Inferences
- OWLv2-base's honest zero-shot level is ~27 AP / 29.6 APr LVIS (self-trained) or ~41.8 AP if the ensemble's LVIS fine-tune component counts; the ensemble sits between. ODinW13 ~48-49.
- SAM 3 is the only open-weight model ahead of OWLv2 on all three axes relevant here: open-vocab text (LVIS, ODinW 61.0 vs 48.8), exemplar prompting, and diverse domains (SA-Co, ODinW). On RF100-VL (aerial/medical/industrial domains), all zero-shot models are weak (~15 AP) — few-shot exemplars matter more than model choice there.
- LLMDet-L is the best open pure-box detector on LVIS, but SAM 3's own table shows it collapses on SA-Co (6.5 cgF1), i.e. poor calibration/negative-phrase rejection — bad for a vocabulary scan where most names are absent.

### Gaps
- No verified number for OWLv2-B/16 *ensemble* LVIS AP.
- YOLO-World v2 absolute LVIS numbers not fetched (only relative to YOLOE).
- Grounding DINO 1.0 Swin-T/B original LVIS numbers not fetched (only SAM 3 cgF1 14.7, COCO 45.7, ODinW13 49.7).
- Florence-2, Molmo, PaliGemma 2: no benchmark numbers gathered (budget). Florence-2 is generally reported weak on open-vocab LVIS; not verified here.
- APE license and weights status not verified.

## Q2. Image-exemplar ("find alike") support and quality

### Takeaway
Native exemplar prompting with open weights: SAM 3 (boxes, positive and negative, optionally combined with text) and YOLOE (SAVPE visual prompts, boxes + optional refer_image). T-Rex2 / DINO-X / T-Rex-Omni do it best in their papers but are API-only. SAM 3 with one exemplar beats T-Rex2 by +10.3 AP+ on LVIS, +18.3 on COCO, +20.5 on ODinW.

### Cited Findings
- SAM 3 accepts short noun phrases, image exemplars (positive or negative), or both; exemplars help most when the model misses instances or the concept is rare. — [SAM 3 paper](https://arxiv.org/html/2511.16719v2)
- SAM 3 with one exemplar beats T-Rex2 in AP+ by +18.3 COCO, +10.3 LVIS, +20.5 ODinW; COCO AP+ rises 58.8 (text) to 78.1 (text+exemplar). — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)
- HF Transformers Sam3 supports single-box exemplar prompts, multiple positive/negative boxes (`input_boxes`, `input_boxes_labels`, xyxy absolute pixels), and mixed text/box batches. — [Transformers SAM3 docs](https://huggingface.co/docs/transformers/en/model_doc/sam3)
- YOLOE visual prompts: `model.predict(visual_prompts={"bboxes":..., "cls":...})`, optional `refer_image` for cross-image exemplar; default conf 0.05 for visual prompts. LVIS VP AP: 26s 28.6, 26l 36.3, 26x 38.5. — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- YOLO-World has no visual-prompt mode; YOLOE does via SAVPE. — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- T-Rex2 integrates text and visual prompts; access via API key. DINO-X also supports T-Rex2-style visual prompts. — [T-Rex2 paper](https://arxiv.org/html/2403.14610v1); [T-Rex repo](https://github.com/IDEA-Research/T-Rex); [DINO-X paper](https://arxiv.org/html/2411.14347v2)
- T-Rex-Omni adds negative visual prompts to generic detection. — [T-Rex-Omni](https://arxiv.org/html/2511.08997v1)
- OWL-ViT v1 one-shot image-conditioned detection: 41.8 AP50 on unseen COCO categories (no OWLv2 image-conditioned number found). — [OWL-ViT paper](https://ar5iv.arxiv.org/html/2205.06230)

### Inferences
- SAM 3 is the clear upgrade for "find alike": exemplar box + optional class name, negative boxes for user-rejected false positives (maps naturally to an annotation UI "not this" click), and masks come out directly (could replace the SAM 2.1 tiny outline step for these hits).
- YOLOE visual prompts are cheap and already integrable via Ultralytics, but VP AP (28.6 for 26s) is below text AP; good as fast fallback, not as quality upgrade.

### Gaps
- No FSC-147 numbers found for SAM 3, YOLOE, or OWLv2 in this pass.
- No direct head-to-head of OWLv2 image-guided mode vs SAM 3 exemplar mode.

## Q3. License, weights, size, latency, ONNX practicality

### Takeaway
SAM 3: custom "SAM License" (royalty-free, commercial allowed, with use exclusions), gated HF weights, 848M params, ~30 ms/image on H200, community ONNX exports exist (no official tooling). YOLOE: Ultralytics, ONNX export official but prompts get baked in at export. MM-Grounding-DINO: in HF Transformers, ONNX exportable only with custom kernels disabled. DINO-X / T-Rex2 / Grounding DINO 1.5/1.6: API only.

### Cited Findings
- SAM 3 license: "SAM License" (custom, published 2025-11-19); royalty-free, permits commercial use; must pass license to recipients; excludes military/weapons/nuclear/espionage/ITAR/sanctioned parties; Meta can change terms. Unlike SAM/SAM 2 (Apache-2.0). — [Roboflow license summary](https://roboflow.com/model-licenses/segment-anything-3); [HF LICENSE](https://huggingface.co/facebook/sam3/blob/main/LICENSE); [ScanCode entry](https://scancode-licensedb.aboutcode.org/sam-2025-11-19.html)
- Some HF access requesters describe it as non-commercial; these are user statements, not authoritative. — [HF discussion](https://huggingface.co/facebook/sam3/discussions/420)
- SAM 3 weights gated: request access on HF, authenticate with `hf auth login`. 848M params; detector (DETR-based) + tracker share vision encoder. Needs Python 3.12+, PyTorch 2.7+, CUDA 12.6+. — [SAM 3 repo](https://github.com/facebookresearch/sam3)
- SAM 3.1 "Object Multiplex" released 2026-03-27 (facebook/sam3.1), faster multi-object video tracking. — [SAM 3 repo](https://github.com/facebookresearch/sam3)
- SAM 3 latency ~30 ms per image with 100+ objects on H200. — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)
- SAM 3 ONNX: no official Meta export tooling; optimum-onnx lacks native SAM 3 support. Community exports: danilobukvic/sam3-text-onnx (vision encoder + text encoder + decoder), vietanhdev samexporter (`samexporter.export_sam3`, opset 18, MIT code, used by AnyLabeling), Luminia/sam3-v2-onnx (~887 MB, 1008x1008), greenjava FP16, wW-Ww DirectML, comicbox SAM 3.1 export. — [danilobukvic](https://huggingface.co/danilobukvic/sam3-text-onnx); [vietanhdev](https://huggingface.co/vietanhdev/segment-anything-3-onnx-models); [Luminia](https://huggingface.co/Luminia/sam3-v2-onnx); [greenjava](https://huggingface.co/greenjava/sam3-onnx); [wW-Ww](https://huggingface.co/wW-Ww/sam3-ONNX); [comicbox](https://huggingface.co/comicbox/sam3.1-comicapp-onnx)
- Not verified which community exports support exemplar-box prompts (vs text + interactive points/boxes only).
- YOLOE ONNX: `model.export(format="onnx")`; prompted classes are baked into weights, exported model rejects `set_classes()` and `visual_prompts=`; re-export from .pt to change classes. Prompt-free ONNX export not stated. — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- YOLOE CPU forward pass +19% from 80 to 1,203 classes, +89% at 4,585 classes (26s). — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- MM-Grounding-DINO in HF Transformers (`AutoModelForZeroShotObjectDetection`); config flag disables custom CUDA/CPU kernels, required for ONNX export. Released to research community via MMDetection. — [HF docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino); [paper](https://arxiv.org/pdf/2401.02361.pdf)
- DINO-X: demo/API via DINO-X-API repo; no open weights found. T-Rex2: API key access; T-Rex repo uses "IDEA License 1.0". — [DINO-X API](https://github.com/idea-research/dino-x-api); [T-Rex repo](https://github.com/idea-research/T-Rex)
- Grounding DINO 1.5 Pro numbers exist in SAM 3 comparison (ODinW13 58.7) but model is API-served. — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2)
- Rex-Omni: code on IDEA GitHub; a Gitee mirror lists license "Not specified". — [Gitee mirror](https://gitee.com/baymaxai_admin/Rex-Omni); [paper](https://arxiv.org/abs/2510.12798v1)

### Inferences
- On an RTX A6000 (48 GB) SAM 3 (848M) fits easily; expect latency maybe 2-4x the H200 30 ms figure (inference, not measured).
- SAM 3 text/vocab mode cost: each noun phrase is a separate prompt through the detector head; the image encoding is shared, so a 100-name vocabulary costs one encoder pass + 100 light decoder passes (or batched). Heavier than OWLv2's single pass with all queries, but feasible on one A6000 for interactive use if batched.
- YOLOE baked-prompt ONNX makes ONNX useless for per-request exemplars/text; use YOLOE in PyTorch (Ultralytics) or keep the existing prompt-free ONNX only.
- Licensing risk: Ultralytics YOLOE/YOLO26 are AGPL-3.0 per general knowledge (not verified on this page, see Gaps) — already in stack, so no change.

### Gaps
- Ultralytics docs page did not state license; AGPL-3.0 assumed, unverified this session.
- Grounding DINO 1.0 Apache-2.0 and Florence-2 MIT are from prior knowledge, not verified this session.
- LLMDet license and ONNX path not checked (it is Grounding-DINO-based; likely same deformable-attention kernel ONNX issue — inference only).
- No measured A6000 latency found for any candidate.

## Q4. Best drop-in replacement / addition for the three uses (1 day vs later)

### Takeaway
Single best addition: SAM 3 (facebook/sam3 or sam3.1) via HF Transformers in PyTorch on the GPU box, used for (a) exemplar "find alike" with positive/negative boxes and (b) "find by name"; keep OWLv2-base temporarily for (c) vocabulary scoring or batch the vocab through SAM 3 once latency is measured. ONNX for SAM 3 is a later step (community exports only). Fast companion: YOLOE-26l/x text mode in PyTorch for cheap vocabulary scans.

### Cited Findings
- SAM 3 leads OWLv2 on LVIS, SA-Co, COCO, ODinW-13 (61.0 vs ~48.8) and supports exemplar + negative prompts and masks. — [SAM 3 paper v2](https://arxiv.org/html/2511.16719v2); [Transformers SAM3 docs](https://huggingface.co/docs/transformers/en/model_doc/sam3)
- YOLOE-26x text LVIS 40.6 vs OWLv2-B/16 ST 27.0 / ST+FT 41.8 at 55M params. — [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe); [OWLv2 paper](https://arxiv.org/html/2306.09683v3)

### Inferences
- 1-day integration path: `pip install transformers` (version with Sam3), gate-approved HF token, new `inference/sam3.py` backend in PyTorch (not ONNX) behind same route interface as owl.py; exemplar route sends user box as positive `input_boxes` plus the class name as text; rejected detections become negative boxes. Cite SAM 3 (arXiv 2511.16719, SAM License) in rules.md per project citation rule.
- Deviation from "ONNX Runtime" architecture is the main cost; if ONNX is mandatory, the vietanhdev/samexporter or danilobukvic exports are the starting point, but exemplar-box support in those graphs must be verified first — likely more than 1 day.
- Second-tier: upgrade YOLOE-11s prompt-free to YOLOE-26l/x (text and prompt-free) — small win, AGPL like current stack.
- Not recommended now: DINO-X / T-Rex2 / Grounding DINO 1.5/1.6 (API-only, external data sharing, conflicts with self-hosted design); LLMDet (weak negative rejection on SA-Co); OWLv2-large (only ~+6 AP LVIS ST over base, slower, same weaknesses); Rex-Omni (3B MLLM, unclear license, F1-style outputs without calibrated scores).

### Gaps
- No direct A6000 benchmark of SAM 3 vs OWLv2 on medical/aerial domains; RF100-VL zero-shot (~15 AP for all) suggests medical/aerial stays hard without exemplars.
- SAM 3 calibrated score quality for 100-name vocabulary scanning not quantified beyond cgF1 / SA-Co negatives.
