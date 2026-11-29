# Zero-shot / prompt-based medical and microscopy segmentation models for a general-purpose annotation app

Research date: 2026-11-29. Current app stack: SAM 2.1 tiny (ONNX) for clicks and boxes, OWLv2-base for text and exemplar detection, generic YOLO detectors. Hardware: 1x RTX A6000. No training happens at labeling time.

## Q1. Prompted medical segmentation: MedSAM, MedSAM2, LiteMedSAM, SAM-Med2D, SAM-Med3D vs SAM 2. Is SAM 2.1 large already close to MedSAM?

### Takeaway
No. With box prompts on 2D medical images, MedSAM (ViT-B) beats every SAM2 size by a wide margin on ultrasound, OCT, X-ray, mammography and MR (5-18 Dice points). The gap is small on CT, endoscopy, dermoscopy and fundus (1-4 points). On light microscopy MedSAM is much worse than SAM2 (0.69 vs 0.84). SAM2-Large is not consistently better than SAM2-Tiny. MedSAM2 (fine-tuned from SAM2.1-Tiny, Apache-2.0) is the natural drop-in for the existing SAM 2.1 tiny ONNX pipeline. It targets 3D volumes and video. No official ONNX export exists for any MedSAM variant.

### Cited Findings
- Ma et al., "Segment Anything in Medical Images and Videos: Benchmark and Deployment" (arXiv 2408.03322, 6 Aug 2024). It benchmarks SAM1-B/L/H, SAM2-T/S/B/L and MedSAM on 11 2D modalities with a **bounding-box prompt**. — [arXiv abs](https://arxiv.org/abs/2408.03322); [HTML](https://arxiv.org/html/2408.03322)
- Table 1 average DSC from that paper (SAM2-T / SAM2-L / MedSAM): CT 0.906 / 0.917 / 0.957; MR 0.890 / 0.886 / 0.951; PET 0.787 / 0.773 / 0.816; Ultrasound 0.779 / 0.787 / 0.940; X-ray 0.784 / 0.782 / 0.857; Dermoscopy 0.893 / 0.907 / 0.920; Endoscopy 0.937 / 0.932 / 0.967; Fundus 0.934 / 0.947 / 0.950; Mammography 0.750 / 0.760 / 0.832; OCT 0.641 / 0.627 / 0.817; Light microscopy 0.843 / 0.832 / 0.687. — [arXiv HTML](https://arxiv.org/html/2408.03322)
- The same paper says SAM2-L did not give the best result in 8 of 11 2D modalities, so a larger SAM2 is not consistently better. SAM2 beat SAM1 on MR, dermoscopy and light microscopy and was worse on PET and OCT. — [arXiv HTML](https://arxiv.org/html/2408.03322)
- MedSAM: ViT-B, fine-tuned from `sam_vit_b_01ec64.pth`. It takes box prompts (CLI `--box`, GUI box drawing) and 1024x1024 input. Code is Apache-2.0. Paper: Ma et al., *Nature Communications* 15:654 (2024). Weights are on Google Drive. — [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM)
- LiteMedSAM: released Jan 2024 as the baseline for the CVPR 2024 "MedSAM on Laptop" challenge. The README calls it "10x faster than MedSAM". Its image encoder has 5.7M params vs 89.7M for MedSAM. It was built by distillation and targets CPU or edge use. — [MedSAM repo](https://github.com/bowang-lab/MedSAM); [Efficient MedSAMs, arXiv 2412.16085](https://arxiv.org/html/2412.16085v1)
- A challenge entry shipped a quantized MedSAM through OpenVINO, which is not ONNX Runtime. — [arXiv 2412.11186](https://arxiv.org/pdf/2412.11186)
- MedSAM2 (arXiv 2504.03600, 4 Apr 2025): fine-tuned from SAM2 on more than 455k 3D image-mask pairs and 76k video frames. It targets 3D medical images and medical video. The authors report that the human-in-the-loop pipeline cuts annotation cost by more than 85%. — [arXiv abs](https://arxiv.org/abs/2504.03600)
- The MedSAM2 repo is Apache-2.0. Training starts from `sam2.1_hiera_tiny.pt`, the same architecture as the app's current SAM 2.1 tiny. Inference scripts cover 3D CT and video. An "Efficient MedSAM2" for CPU inference followed (FLARE 2025, Jul 2025). No ONNX export is mentioned. — [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2)
- The MedSAM2 paper reports that it beats SAM2.1 variants on most tasks, with the largest gains on hard cases. The exceptions were MRI organs (-9.22%) and PET lesions (-2.74%) vs the best SAM2.1. A secondary summary cites hard endoscopy polyps at 92.22% vs 83.43-87.47% for SAM2.1 variants. — [arXiv PDF](https://arxiv.org/pdf/2504.03600); [Neurohive summary (secondary)](https://neurohive.io/en/state-of-the-art/medsam2-open-source-sota-3d-medical-image-and-video-segmentation-model/)
- Independent result, spinal endoscopy with a single click: MedSAM 2.1 Dice 0.918 vs SAM 2.1 0.724. SAM 2.1 overtook it only at 10 refinement clicks (0.947). — [PubMed 42563308](https://pubmed.ncbi.nlm.nih.gov/42563308/)
- Counterexample, left atrium 3D LGE MRI: MedSAM1 Dice 0.77 vs MedSAM2 0.55. — [arXiv 2411.05963](https://arxiv.org/pdf/2411.05963)
- SAM-Med2D: trained on about 4.6M images and 19.7M masks (SA-Med2D-20M). It takes point, box and mask prompts. Code is Apache-2.0; dataset terms may differ. The repo's MICCAI-2023 generalization table shows plain SAM beating SAM-Med2D with box prompts on some sets (CrossMoDA23: 78.98 vs 70.51), while the adapter-dropped SAM-Med2D* scores 84.62. A secondary source reports +17.67% Dice over SAM with box prompts and 70.01% vs 18.94% with a 1-point prompt (not verified against the primary source). — [openmedlab/SAM-Med2D](https://github.com/openmedlab/SAM-Med2D); [arXiv 2308.16184](https://arxiv.org/abs/2308.16184v1); [SA-Med2D-20M arXiv 2311.11969](https://arxiv.org/pdf/2311.11969.pdf)
- samexporter (MIT) exports SAM1, MobileSAM, EfficientSAM, SAM2/2.1 T/S/B+/L and SAM3 ViT-H, which supports text, point and rectangle prompts. MedSAM appears only as a possible future addition. LiteMedSAM is not supported. — [vietanhdev/samexporter](https://github.com/vietanhdev/samexporter)

### Inferences
- MedSAM is a fine-tuned SAM ViT-B with an unchanged architecture. LiteMedSAM is a TinyViT/MobileSAM-style distilled model. Both should export to ONNX with the standard SAM1 or MobileSAM exporter code (samexporter's SAM ViT-B / MobileSAM paths) by loading the MedSAM state_dict. This has not been verified.
- MedSAM2 has the SAM2.1-Hiera-Tiny architecture. The samexporter `sam2.1_hiera_tiny` path should accept its checkpoint, which keeps the app's existing ONNX decoder code. This is the lowest-effort integration. Not verified: config or key names may differ.
- For 2D modalities the app cares about, MedSAM gives the largest box-prompt gains on chest X-ray (+7 pts), ultrasound (+15) and OCT (+18). Gains on endoscopy polyps (+3) and dermoscopy (+1-2) are modest. On microscopy MedSAM is worse, so it must not be used for cells.
- MedSAM is trained mainly on box prompts. Click-only prompting may be weaker than box prompting, and the app should prefer boxes in a "medical" outline mode.

### Gaps
- No published head-to-head of SAM 2.1-Large (rather than SAM2-L) vs MedSAM or MedSAM2 on 2D. The 2408.03322 numbers are SAM2 (Jul 2024), not 2.1.
- SAM-Med3D was not researched (3D-only, out of scope for 2D annotation).
- Exact MedSAM2 checkpoint sizes were not stated on the repo page.
- I did not identify the winner of the CVPR 2024 or 2025 MedSAM-on-Laptop challenge. See the challenge summary [arXiv 2412.16085](https://arxiv.org/html/2412.16085v1).

## Q2. Text-prompted medical detection and segmentation: BiomedParse, BiomedCLIP, MedROV, TotalSegmentator/VISTA3D

### Takeaway
BiomedParse v1 is the only mature open model that takes plain text ("glandular structure in colon pathology") and returns masks on 2D medical images across nine modalities. It covers CT, MRI, X-ray, ultrasound, pathology, endoscopy, dermoscopy, fundus and OCT. It reports large gains over SAM and MedSAM when those must find objects without boxes. Its code is Apache-2.0, but use is research-only and the weights are large (v2 checkpoint about 4.46 GB). It has no ONNX export. BiomedCLIP (MIT, research-only) is a cheap way to name or re-rank SAM regions. MedROV (WACV 2026) is the first open-vocabulary medical detector with released code. TotalSegmentator and VISTA3D are 3D-CT-only and not useful for 2D web annotation.

### Cited Findings
- BiomedParse v1 is 2D and covers CT, MRI, ultrasound, X-ray, pathology, endoscopy, dermoscopy, fundus and OCT (100+ tasks). v2 (BoltzFormer architecture) is 3D and covers CT, MRI, ultrasound, PET and 3D microscopy (200+ tasks), with built-in existence detection. v2 completed 15 Oct 2025 and ranked #1 in the CVPR 2025 text-guided 3D challenge. On 9 Sep 2026 Detectron2 was dropped and v2 2D inference/training support was added, but pretrained 2D v2 weights are not yet released. The repo recommends v1 for 2D. — [microsoft/BiomedParse](https://github.com/microsoft/BiomedParse)
- BiomedParse input: 8-bit grayscale or RGB, resized to 512. Text prompts can be joined with `[SEP]`. Output is per-prompt masks plus existence probabilities. Code is Apache-2.0. Use is limited to research and development, not clinical. The checkpoint `biomedparse_v2.ckpt` is about 4.46 GB on HF. ONNX is not mentioned. — [microsoft/BiomedParse](https://github.com/microsoft/BiomedParse); [MSR blog](https://www.microsoft.com/en-us/research/blog/biomedparse-a-foundation-model-for-smarter-all-in-one-biomedical-image-analysis/)
- A community port states the BiomedParse weights are CC-BY-NC-SA-4.0. This is a secondary source and unconfirmed by Microsoft. — [MedMLX/biomedparse-mlx](https://github.com/MedMLX/biomedparse-mlx)
- BiomedParse (Nature Methods, Nov 2024) was evaluated on 102,855 test image-mask-label triples across 9 modalities. It beat SAM and MedSAM even when those had oracle boxes. When SAM or MedSAM used Grounding DINO to propose boxes, the gap was 75-85 absolute Dice points. On irregular objects it scored Dice 0.857, 39.6% above the best competitor. The authors caution that some test data may overlap the training data of competitors. — [arXiv 2405.12971](https://arxiv.org/pdf/2405.12971); [News-Medical summary](https://www.news-medical.net/news/20241121/BiomedParse-transforms-biomedical-image-analysis-with-groundbreaking-precision-and-scalability.aspx)
- For one text prompt, "glandular structure in colon pathology", the news summary reports median Dice 0.942 vs below 0.75 for SAM and MedSAM without boxes. One text prompt replaces about 430 per-cell box operations. — [News-Medical](https://www.news-medical.net/news/20241121/BiomedParse-transforms-biomedical-image-analysis-with-groundbreaking-precision-and-scalability.aspx); [MSR blog](https://www.microsoft.com/en-us/research/blog/biomedparse-a-foundation-model-for-smarter-all-in-one-biomedical-image-analysis/)
- BiomedCLIP (PubMedBERT_256 + ViT-B/16, 224 px) is trained on PMC-15M (15M figure-caption pairs: microscopy, radiography, histology) and supports zero-shot classification. License is MIT, but the model card says deployed use, commercial or otherwise, is out of scope. Paper: NEJM AI 2024. — [HF model card](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
- MedROV (arXiv 2511.20650, 25 Nov 2025; WACV 2026) is real-time open-vocabulary detection for medical imaging at 70 FPS. It uses BiomedCLIP and the Omnis dataset (about 600K detection samples, 9 modalities). It reports +40 mAP50 over the previous medical foundation detection model and +3 mAP50 over closed-set detectors. Code, dataset and model are at github.com/toobatehreem/MedROV. — [arXiv](https://arxiv.org/abs/2511.20650); [WACV 2026 paper](https://openaccess.thecvf.com/content/WACV2026/papers/Sheikh_MedROV_Towards_Real-Time_Open-Vocabulary_Detection_Across_Diverse_Medical_Imaging_Modalities_WACV_2026_paper.pdf)
- UniBiomed is a grounded biomedical VLM, published in Nature Communications in 2026. — [arXiv 2504.21336](https://arxiv.org/pdf/2504.21336); [lab page](https://smartx.cse.ust.hk/2026/06/11/unibiomed/)

### Inferences
- The cheapest path to "name a region" is an optional BiomedCLIP re-ranker. The flow: SAM or MedSAM mask, then crop, then BiomedCLIP scoring against the user's label text. It is ViT-B sized, so it should be easy to export to ONNX (standard open_clip). This has not been verified.
- BiomedParse v1 is the strongest text-to-mask option for 2D medical. It is heavy (SEEM/X-Decoder-based, multi-GB) and has no ONNX, so it should run as an optional PyTorch sidecar, not inside the ONNX Runtime path. Licensing (research-only, possibly NC weights) must be shown to users.
- MedROV is the only candidate that matches the app's OWLv2-style "text in, boxes out" contract for medical images. It is new and unproven: license and weights quality are not verified.

### Gaps
- MedROV code license, weights size and ONNX status were not checked.
- The TotalSegmentator and VISTA3D details (3D CT only) were not fetched in this session. Treat them as out of scope for 2D.
- MedCLIP-SAM and other 2025-2026 grounded medical VLMs were not researched in depth.
- The BiomedParse weights license is not confirmed from a primary Microsoft source.

## Q3. Microscopy and cells: Cellpose-SAM, CellSAM, micro-sam, StarDist. Can they "segment every cell" in blood smears?

### Takeaway
Cellpose-SAM (Cellpose v4; `cpsam`, updated to `cpsam_v2` in June 2026) is the strongest generalist "segment every cell" model with no prompt. A 2025-26 benchmark found it beat CellSAM on most metrics. Its code is BSD-3, but the models are trained on CC-BY-NC data, which limits commercial use. micro-sam (MIT) adds SAM-based automatic and interactive microscopy segmentation with microscopy-tuned SAM weights. These can replace SAM 2.1 tiny for clicks on cells. CellSAM (Apache-2.0 code) runs a detector plus SAM with no prompt. No source tested blood smears specifically.

### Cited Findings
- Cellpose GitHub: the v4.2+ update (June 2026) adds DINOv3-based `cpdino` and `cpdino-vitb` and an updated `cpsam_v2`, which "predicts fewer spurious masks in low-contrast regions". The README claims "superhuman generalization" and robustness to noise, blur, undersampling, contrast inversion, channel order and object size. It needs at least 8 GB RAM. ONNX is not mentioned. — [MouseLand/cellpose](https://github.com/mouseland/cellpose)
- Cellpose license: the repo lists BSD-3-Clause, but the badge links a file labeled GPL v3 (inconsistent). All Cellpose models are trained on CC-BY-NC data, and the dataset is CC-BY-NC. — [MouseLand/cellpose](https://github.com/mouseland/cellpose); [libraries.io](https://libraries.io/pypi/cellpose)
- Cellpose-SAM paper: Pachitariu, Rariden, Stringer, bioRxiv, May 2025. It grafts SAM's pretrained transformer backbone onto the Cellpose framework. — [bioRxiv PDF](https://www.biorxiv.org/content/biorxiv/early/2025/05/01/2025.04.28.651001.full.pdf)
- CellSAM (Van Valen lab): code is Apache-2.0. It extends SAM with the CellFinder detector, which generates box prompts automatically. It covers brightfield, fluorescence and phase across bacteria, tissue, yeast and cell culture. The training data is for non-profit use. The preprint is bioRxiv 10.1101/2023.11.17.567630. — [vanvalenlab/cellSAM](https://github.com/vanvalenlab/cellSAM); [arXiv 2311.11004](https://arxiv.org/pdf/2311.11004)
- A benchmark found Cellpose-SAM beat CellSAM on most metrics, with CellSAM best on fluorescence. Another paper found StarDist more versatile than CellSAM on RGB images. — [arXiv 2603.17845](https://arxiv.org/html/2603.17845); [CellSeg1 arXiv 2412.01410](https://arxiv.org/html/2412.01410v1)
- micro-sam: MIT license. Supports 2D and 3D automatic segmentation, including an Automatic Prompt Generation (APG) mode, plus interactive segmentation. `micro-sam2` models are trained on microscopy data, and special-purpose histopathology and medical models exist. μSAM1 was published in Nature Methods (s41592-024-02580-4). ONNX is not mentioned on the README. — [computational-cell-analytics/micro-sam](https://github.com/computational-cell-analytics/micro-sam)
- The 2D benchmark in arXiv 2408.03322 shows MedSAM is poor on light microscopy (DSC 0.687) compared with SAM2-T (0.843). — [arXiv HTML](https://arxiv.org/html/2408.03322)

### Inferences
- For blood smears (dense, round, brightfield RGB RBCs and WBCs), Cellpose-SAM's "segment all" is the most plausible zero-shot option. It handles RGB and variable object size by design. This is not verified on blood smears.
- Cellpose runs in PyTorch, not ONNX, and uses flow-field postprocessing in Python. It fits best as an optional "auto-segment cells" backend endpoint.

### Gaps
- No primary-source AP numbers for Cellpose-SAM vs Cellpose3, CellSAM or micro-sam (the bioRxiv fetch returned HTTP 429).
- StarDist license and its zero-shot quality on H&E or brightfield were not fetched.
- No benchmark found on blood-smear datasets (for example BCCD) for any of these models.
- CellSAM and Cellpose-SAM model sizes were not stated on the repo pages.

## Q4. ONNX availability, sizes, licenses: summary table

### Takeaway
None of the medical or cell models ship official ONNX. The cheapest ONNX path reuses existing exporters for architecture-identical fine-tunes: MedSAM2 uses the SAM2.1-tiny exporter, and MedSAM and LiteMedSAM use the SAM1 ViT-B or MobileSAM exporters. BiomedParse and Cellpose-SAM need PyTorch sidecars.

### Cited Findings
| Model | Prompt | Dim / modality | Code license | Weights / use | ONNX | Source |
|---|---|---|---|---|---|---|
| MedSAM | box | 2D, 11 modalities | Apache-2.0 | Google Drive ckpt | none official | [repo](https://github.com/bowang-lab/MedSAM) |
| LiteMedSAM | box | 2D/3D-slices, CPU | Apache-2.0 | 5.7M-param encoder | none official; OpenVINO used by challenge entrants | [repo](https://github.com/bowang-lab/MedSAM), [2412.16085](https://arxiv.org/html/2412.16085v1), [2412.11186](https://arxiv.org/pdf/2412.11186) |
| MedSAM2 | box/point, propagation | 3D + video (SAM2.1-Tiny base) | Apache-2.0 | download.sh | none official | [repo](https://github.com/bowang-lab/MedSAM2) |
| SAM-Med2D | point/box/mask | 2D | Apache-2.0 | dataset terms differ | not found | [repo](https://github.com/openmedlab/SAM-Med2D) |
| BiomedParse v1/v2 | text | v1 2D 9 modalities; v2 3D (+2D code) | Apache-2.0 | research only; possibly CC-BY-NC-SA (unconfirmed); v2 ckpt about 4.46 GB | not mentioned | [repo](https://github.com/microsoft/BiomedParse), [MLX port](https://github.com/MedMLX/biomedparse-mlx) |
| BiomedCLIP | text-image scoring | 2D, 224 px | MIT | research only, no deployed use | not mentioned | [HF](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) |
| MedROV | text to boxes | 2D, 9 modalities, 70 FPS | unknown | code+model released | unknown | [arXiv](https://arxiv.org/abs/2511.20650) |
| Cellpose-SAM | none (auto) | 2D/3D microscopy | BSD-3 (GPL badge conflict) | trained on CC-BY-NC data | not mentioned | [repo](https://github.com/mouseland/cellpose) |
| CellSAM | none (auto) | 2D microscopy | Apache-2.0 | data non-profit | not mentioned | [repo](https://github.com/vanvalenlab/cellSAM) |
| micro-sam | point/box/auto | 2D/3D microscopy, EM | MIT | — | not mentioned | [repo](https://github.com/computational-cell-analytics/micro-sam) |
| SAM 2.1 T/S/B+/L, SAM3 | point/box (+text for SAM3) | general | samexporter MIT | upstream | yes, via samexporter | [samexporter](https://github.com/vietanhdev/samexporter) |

### Inferences
- samexporter supports SAM3 ViT-H with text, point and rectangle prompts. If SAM3 is not already in the app, it is a general-purpose text-to-mask alternative to OWLv2 worth testing on medical images. Its medical accuracy was not researched here.

### Gaps
- No verified ONNX export exists for MedSAM, LiteMedSAM or MedSAM2. Feasibility is inferred from shared architecture.

## Q5. Best one or two practical additions for a general-purpose app (optional modes)

### Takeaway
1. **"Medical outline" mode: MedSAM2 or MedSAM weights swapped into the existing SAM ONNX click/box path.** MedSAM2 shares the SAM2.1-tiny architecture and is Apache-2.0. Use box prompts. Expect large gains on X-ray, ultrasound and OCT and small gains on endoscopy and dermoscopy. Do not use it on microscopy.
2. **"Segment all cells" mode: Cellpose-SAM (`cpsam` / `cpsam_v2`) as a PyTorch sidecar endpoint.** Show the CC-BY-NC model-data caveat. micro-sam (MIT) is the permissive alternative.

Optional third choice for text naming: BiomedCLIP re-ranking of masks (MIT, research-only). BiomedParse v1 is the heavier option when users need text-to-mask on medical 2D. All of these should be user-toggled modes, so the default generic pipeline stays unchanged.

### Cited Findings
- MedSAM beats SAM2 on most 2D medical modalities but loses on light microscopy. — [arXiv 2408.03322](https://arxiv.org/html/2408.03322)
- MedSAM2 is fine-tuned from SAM2.1 Hiera Tiny and is Apache-2.0. — [MedSAM2 repo](https://github.com/bowang-lab/MedSAM2)
- BiomedParse beats SAM and MedSAM on text-only detection by 75-85 Dice points vs Grounding-DINO-box pipelines. Use is research-only. — [arXiv 2405.12971](https://arxiv.org/pdf/2405.12971); [repo](https://github.com/microsoft/BiomedParse)
- Cellpose-SAM is a generalist that beat CellSAM in an independent benchmark. Its model training data is CC-BY-NC. — [cellpose repo](https://github.com/mouseland/cellpose); [arXiv 2603.17845](https://arxiv.org/html/2603.17845)

### Inferences
- Integration effort, low to high: MedSAM2 or MedSAM weight swap via the existing exporter (low; only checkpoint mapping), then a BiomedCLIP re-ranker (low to medium), then a Cellpose-SAM sidecar (medium; new endpoint and polygon conversion from label masks), then BiomedParse (high; 4+ GB, own preprocessing, research-only license).
- Cite all chosen models in rules.md per the project citation rule.

### Gaps
- No direct measurement on the app's own test images. A quick A/B on 5-10 images per modality is recommended before committing.
