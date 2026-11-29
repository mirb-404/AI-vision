# Industry AI-Assist Functionality and Robustness vs Our App (as of 2026-11-29)

Scope: AI-assist depth, robustness, exemplar labeling. Team, workforce, pricing and enterprise features are excluded. This note builds on `research_notes/AI image annotation landscape/competitor_tools.md` and does not repeat it. Research budget was about 16 tool calls, so several cells in the matrix come from secondary sources or are unknown (marked "?"). Only primary docs fetched in this pass are cited as confirmed.

## Q1. Feature matrix: which tools offer which AI-assist capabilities

### Takeaway
Every tool has SAM-family click/box segmentation. By late 2026, text-prompt "find all X" (mostly SAM 3) and an exemplar "find more like this" mode are near-standard among leaders (Roboflow, CVAT, V7, X-AnyLabeling, T-Rex Label). Exemplar mode is mostly within one image. Cross-image exemplar search is rarer (T-Rex Label, Roboflow Label by Example). Active learning plus retraining is uncommon in labelers. Label Studio Enterprise and Encord's curation layer are the clear cases.

### Matrix
Legend:
- Y = confirmed in a source fetched this pass.
- (Y) = from a secondary source or the earlier note.
- ? = not found.
- N = docs indicate absent.

| Capability | Roboflow | CVAT | Label Studio | Encord | V7 Darwin | SuperAnnotate | Labelbox | T-Rex Label | Segments.ai | X-AnyLabeling | **Our app** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Click/box interactive seg (SAM) | Y (Smart Select, in-browser SAM) | Y (SAM 2, SAM 3 visual) | (Y) SAM 2 backend | Y SAM 3 native | Y | (Y) Magic Select | ? | Y (mask in visual mode) | Y (SAM hover-click, Autosegment) | Y SAM 1/2/3/3.1, HQ, Mobile, Edge | Y SAM 2.1 |
| Text-prompt auto-label | Y (SAM 3, LLM/VLM Auto Label) | Y (SAM 3, label name as prompt) | (Y) Grounding DINO backend | ? | Y (SAM 3 search) | (Y) unverified | (Y) Foundry LLMs | Y (DINO-X / Grounding DINO, paid) | (Y) Grounding DINO+CLIPSeg (2023) | Y (GDINO, YOLO-World, YOLOE, SAM 3) | Y (find by name, OWLv2) |
| Exemplar "find similar", same image | Y Box Prompting | Y (SAM 3: label + 1 click example) | ? | ? | ? | ? | ? | Y | ? | (Y) visual-prompt models | Y |
| Exemplar across many images | Y Label by Example (up to 10 labeled images) | N (per-image workflow) | ? | ? | ? | ? | ? | Y ("single or multiple images") | ? | ? (batch run exists, exemplar scope undocumented) | Y (OWLv2 all images + check-first-image) |
| Saved exemplar "patterns" across projects, no training | ? | N | N | ? | ? | ? | ? | ? (T-Rex2 paper has generic prompts) | ? | ? | Y |
| Pre-label from closed-vocab detector | Y (trained/public models) | (Y) Nuclio/agents | Y ML backend | Y Agents/pre-label import | (Y) | (Y) | Y MAL import | ? | Y own models | Y (many YOLO) | Y (3 merged YOLO) |
| Batch auto-label whole dataset | Y Auto Label | (Y) auto-annotation | Y | Y Agents | (Y) | (Y) | Y | Y | ? | Y (Ctrl+B) | Y |
| Free preview before batch | Y (no credits) | ? | ? | ? | ? | ? | ? | ? | ? | ? | Y (check-first-image) |
| Confidence threshold UI | Y per-class slider | Y SAM 3 slider | sort by score | N in fetched page | N in changelog | ? | ? | ? | ? | partial (MMGD import only documented) | Y (auto-accept threshold) |
| Size filter on predictions | Y | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? (not listed) |
| Feedback-driven re-prompting (flag FP/miss, rerun) | Y (agent adjusts workflow) | N | N | ? | ? | ? | ? | ? | ? | N | partial (Yes/Rename/No per suggestion) |
| Video tracking / propagation | Y (SAM 3 video) | Y SAM 2 tracker, SAM 3 planned | Y VideoVector | Y | Y improved SAM 3 tracking | (Y) | ? | Y video | Y keyframe interpolation | Y SAM 2/3/3.1-Video, ByteTrack, BoT-SORT | N (images only) |
| Active learning / uncertainty ordering | ? | ? | Y Enterprise (lowest-score-first) | (Y) via Active | ? | ? | ? | ? | ? | N | Y ("label these next") |
| Retraining in the loop | Y (train model, then Label Assist) | (Y) agents | Y Enterprise (train on submit) | (Y) iterative loop | ? | ? | ? | N | ? | N | N (by design: exemplar embeddings, no training) |
| AI-flagged label errors / health checks | ? | ? | ? | Y (vs model predictions, duplicates, outliers) | ? | (Y) QA automation | ? | ? | ? | N (grid view only) | partial (duplicate suppression, no-overlap) |
| Consensus / multi-review QA | (Y) reviewer job | (Y) | Enterprise | Y | ? | (Y) | (Y) | ? | ? | N | N (single user, out of scope) |
| Bulk accept/reject | ? | ? | Community: "Label Tasks As Displayed" | N in fetched page | ? | ? | ? | ? | ? | ? | Y (auto-accept, one-click AI removal) |
| Effort logging, AI vs manual | N | ops analytics only (earlier note) | ? | ? | ? | ? | ? | ? | ? | N | Y |

### Cited Findings
**Roboflow**
- Four AI labeling features:
  - Label Assist: one image, with a foundation, trained or public model.
  - Smart Select: SAM runs in the browser, and one click gives a polygon.
  - Box Prompting: draw examples, then it finds all other instances in the image, e.g. "dozens of identical screws".
  - Auto Label: bulk labeling with a foundation model, a trained model or a Workflow.

  All features use credits. — [Roboflow AI labeling docs](https://docs.roboflow.com/annotate/ai-labeling)
- Auto Label foundation-model list: Gemini 4 Argon/Carbon/Hydrogen/Neon, GPT-6.2 Astra/Sol, GPT-6.1 Terra, SAM 3, Gemini 3.8 Flash, Claude Opus 5.5. Reported as on the page. — [Roboflow AI labeling docs](https://docs.roboflow.com/annotate/ai-labeling)
- Auto Label robustness controls:
  - Per-class "Confidence" slider; the API takes `--confidence` or `--confidence-thresholds`.
  - Non-SAM-3 foundation models return all labels at full confidence, so they get no slider.
  - "Filter by size".
  - Free "Run preview" on sample images, plus "Auto preview".
  - "Compare models": runs on up to 10 labeled images and plots F1 vs credits.
  - Per-label feedback: "Wrong class", "Shouldn't detect this", "Keep this detection", "Flag missing object". The agent then adjusts the workflow and reruns the preview.
  - "Label by Example" shows the model up to 10 labeled images.
  - Output lands in an annotation job assigned to a reviewer. Bulk approve is not described.

  Source: [Roboflow Auto Label docs](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)

**CVAT**
- SAM 3 is integrated in 3 parts:
  - Part 1: visual prompts (clicks and boxes, one object at a time).
  - Part 2: text prompts. The user picks a project label and clicks one example. SAM 3 then finds other matching instances in the same image.
  - Part 3 (planned): SAM 3 video tracking.
- The confidence-threshold slider makes predictions "more or less selective".
- Output is a first pass to be "reviewed and corrected as needed".
- Results are weaker on low-resolution, blurry, crowded or overlapping scenes.
- Limit: 200 objects per frame.
- SAM 3 runs in demo mode on the Free tier.
- The page shows no publication date.

  Source: [CVAT changelog SAM 3 text prompts](https://www.cvat.ai/resources/changelog/sam3-text-prompts)

**Label Studio**
- Active learning works by showing annotators the tasks with the lowest prediction scores.
- "Start model training on annotation submission" retrains the ML backend after each submit or update. Webhooks can drive custom training.
- Next-task predictions come from the latest model version.
- The automated loop is Enterprise only. Community users must sort by prediction score manually and use "Label Tasks As Displayed". Community tasks do not reorder as the model retrains.

  Source: [HumanSignal docs, active learning](https://docs.humansignal.com/guide/active_learning)

**Encord**
- SAM 3 interactive segmentation is native in the Label Editor.
- SAM 2 supports single-click segmentation in images and video.
- Object tracking propagates labels across frames.
- Agents are "automated pre-labeling pipelines that run before tasks reach human annotators".
- Label error detection "compare[s] annotations against model predictions to surface likely labeling mistakes".
- Off-the-shelf quality metrics include duplicate and outlier detection.
- Consensus assigns the same task to multiple annotators.
- Review is single approve/reject. The fetched page mentions neither confidence filtering nor bulk accept.

  Source: [Encord annotation & curation docs](https://docs.encord.com/solutions-documentation/applied-ai/annotation-and-curation)
- Encord Active sorts by "highest confidence false positives" to find label errors. This is a 2022 tutorial, so it may be outdated. — [Encord Active tutorial (Medium)](https://medium.com/cord-tech/how-to-find-and-fix-label-errors-with-encord-active-3145ab1b005b)

**V7 Darwin (changelog 2026-02-04)**
- One click segments a single object.
- Search icon: SAM 3 detects and segments all instances of a class, using the class name as the prompt. V7 says SAM 3 covers about 4M concepts.
- Refinement means the user deletes false positives, adjusts boundaries and adds misses by point-and-click.
- Improved tracking reduces lost tracks and identity swaps.
- No confidence-threshold UI is mentioned.

  Source: [V7 changelog SAM 3](https://www.v7darwin.com/changelog/sam-3-text-prompt-segmentation-and-auto-tracking)

**SuperAnnotate**
- Magic Select is a SAM-based polygon tool. — [SuperAnnotate image annotation](https://superannotate.com/image-annotation-tool)
- Automation of annotation and QA is claimed, without specifics. — [SuperAnnotate automation](https://www.superannotate.com/automation)
- SAM 2/3 text-prompt support on paid plans is reported by a competitor blog only. Unverified. — [Labellerr 2026](https://www.labellerr.com/blog/best-data-annotation-software/amp/)

**Labelbox**
- Model-assisted labeling (MAL) imports pre-labels programmatically. Labelers review, correct and confirm them. A pre-label becomes ground truth only after a human submits it.
- The fetched page does not cover confidence or bulk accept.

  Source: [Labelbox MAL docs](https://docs.labelbox.com/docs/model-assisted-labeling)

**T-Rex Label**
- The user selects an object, and the tool finds and labels similar objects "across single or multiple images". This visual-prompt mode, including masks, is free.
- Text-prompt pre-annotation with DINO-X or Grounding DINO is paid per image.
- Supports bbox and mask, image and video, COCO/YOLO export.

  Sources: [Product Hunt T-Rex Label](https://www.producthunt.com/products/t-rex-label/launches/ai-auto-labeling-by-t-rex-label); [dynamicbusiness review](https://dynamicbusiness.com/ai-tools/t-rex-label-ai-visual-annotation-simplified.html). Both are secondary; trexlabel.com was not fetched.

**Segments.ai**
- Tools: Superpixel 2.0 (ML shape recognition), Autosegment (box to mask), SAM hover-and-click (April 2023), and SAM + Grounding DINO + CLIPSeg pre-labels from dataset categories.
- Keyframe box interpolation.

  Source: [Segments.ai SAM blog](https://segments.ai/?p=4790); [Segments.ai 2D tool](https://segments.ai/data-labeling/2d-image-annotation/)

**X-AnyLabeling**
- v4.0.0 released 2026-08-05; last feature update 2026-11-04 (SAM 3.1 Video with text-prompted multi-object tracking).
- Models:
  - Segmentation: SAM 1/2/3/3.1, SAM-HQ, EdgeSAM, MobileSAM.
  - Trackers: ByteTrack, BoT-SORT, TrackTrack.
  - Grounding: Grounding DINO, YOLO-World, YOLOE, SAM 3.
  - Counting: CountGD, Rex-Omni.
  - Visual-prompting models: GroundingPI, GroundAnything (2026-10-18), WeVisOne-VL (2026-10-28).
- No confidence-threshold UI is documented.
- QA: no review workflow. An image grid for "inspecting annotations" was added 2026-11-03.

  Source: [GitHub X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)

### Inferences
- Our capability set matches the leaders on click seg, text prompt, exemplar and batch auto-label.
- Our cross-image exemplar search with a first-image check matches only T-Rex Label and Roboflow Label by Example in kind. CVAT and V7 exemplar/text modes are per image.
- Our biggest functional hole vs industry is video tracking/propagation, which is universal. It is acceptable if the app scope is images only.

### Gaps
- Labelbox Foundry, SuperAnnotate and V7 confidence/bulk-review UIs were not verified from primary docs.
- No primary trexlabel.com doc fetched.
- Roboflow "Rapid"/instant models were not found in the fetched docs (the pages do not mention them).
- CVAT Nuclio detector specifics were not re-fetched; the earlier note covers AI agents.

## Q2. How tools handle robustness (false positives, review, thresholds, domain shift, retraining, active learning)

### Takeaway
The industry pattern is threshold + human review + optional retraining. Roboflow has the richest FP/miss handling: a per-class slider, a size filter, a free preview, and per-label feedback that re-tunes the job. Encord leads on post-hoc error detection by comparing labels with model predictions and computing duplicate and outlier metrics. Domain shift is handled mainly by retraining your own model (Roboflow, Label Studio, Encord). None of the fetched sources described a no-training adaptation mechanism like our saved exemplar patterns.

### Cited Findings
- False-positive and miss feedback in the Roboflow preview: "Shouldn't detect this", "Wrong class", "Flag missing object", then the agent "adjusts the workflow". Raising the threshold and filtering by size are the documented FP fixes. — [Roboflow Auto Label docs](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)
- Roboflow model choice under domain shift: "Compare models" plots F1 per model on 10 of your labeled images. — [Roboflow Auto Label docs](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)
- Calibration caveat: Roboflow's non-SAM-3 foundation models (LLM/VLMs) return every label at full confidence, so they cannot be thresholded. — [Roboflow Auto Label docs](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)
- CVAT names the SAM 3 failure modes: low resolution, blur, crowding, heavy overlap. It mitigates them with a threshold slider and human correction. — [CVAT SAM 3 text prompts](https://www.cvat.ai/resources/changelog/sam3-text-prompts)
- V7 treats false positives as manual deletion after the SAM 3 search. — [V7 changelog](https://www.v7darwin.com/changelog/sam-3-text-prompt-segmentation-and-auto-tracking)
- Labelbox requires human submission before a pre-label counts as ground truth. — [Labelbox MAL](https://docs.labelbox.com/docs/model-assisted-labeling)
- Encord does post-hoc QA: label-vs-prediction disagreement, duplicate and outlier metrics, consensus, and approve/reject review. — [Encord docs](https://docs.encord.com/solutions-documentation/applied-ai/annotation-and-curation)
- Label Studio Enterprise runs active learning with lowest-score-first ordering and retraining on submit. — [HumanSignal docs](https://docs.humansignal.com/guide/active_learning)
- The SAM tool itself can cost time. In Segments.ai's 2-month internal review (2023), cleaning up inaccurate SAM hover-click edges "almost doubled" time vs Superpixel/Autosegment. — [Segments.ai SAM evaluation](https://segments.ai/?p=3180) (2023, may be outdated)

### Inferences
- Our robustness stack:
  - Yes/Rename/No per suggestion.
  - Auto-accept above a threshold.
  - Check-first-image before cross-image propagation.
  - Duplicate suppression and no-pixel-sharing.
  - One-click AI removal.

  This maps well onto the Roboflow preview-then-batch pattern and the Labelbox human-confirms pattern.
- Missing vs Roboflow:
  - Per-class thresholds.
  - A size filter.
  - "Flag missing object" feeding back into the next run, e.g. adding the missed object as a new exemplar automatically.
- Missing vs Encord: post-hoc "AI-flagged likely errors", meaning a model disagrees with a human label, and outlier labels, e.g. box-size or embedding outliers per class.
- Auto-accept is risky when detector confidence is poorly calibrated under domain shift. Roboflow's full-confidence-LLM caveat shows vendors know this. Report the auto-accept precision in our evaluation.

### Gaps
- No vendor documents how its confidence sliders are calibrated.
- No vendor documents any explicit domain-shift detection.

## Q3. How X-AnyLabeling and T-Rex Label implement visual prompts / exemplar labeling

### Takeaway
- T-Rex Label: the user draws boxes on example objects, and the DINO-X/T-Rex2 visual-prompt detector returns similar objects in that image or across a batch. This is the closest product to our OWLv2 "find alike".
- X-AnyLabeling: visual prompting comes per model (YOLOE visual prompt, CountGD/GeCo counting, GroundingPI/GroundAnything), with batch run via Ctrl+B. The exemplar-scope mechanics are documented only in per-model READMEs, which were not fetched.

### Cited Findings
- T-Rex Label: "manually select objects in an image, then T-Rex Label automatically finds and labels similar objects across single or multiple images". Visual-prompt mode is free; DINO-X/Grounding DINO text mode is paid. — [Product Hunt](https://www.producthunt.com/products/t-rex-label/launches/ai-auto-labeling-by-t-rex-label)
- DINO-X supports text, visual and customized prompts, and its visual prompts follow T-Rex2. — [DINO-X arXiv 2411.14347](https://arxiv.org/html/2411.14347v3)
- T-Rex2 combines text and visual prompts in one detector. Visual prompts cover concepts that text describes poorly. — [T-Rex2 arXiv 2403.14610](https://arxiv.org/html/2403.14610v1)
- T-Rex (v1) was framed as counting by visual prompting. — [T-Rex arXiv 2311.13596](https://ar5iv.labs.arxiv.org/html/2311.13596)
- X-AnyLabeling user guide:
  - Ctrl+A opens the auto-labeling panel; Ctrl+B "Runs the selected model on multiple images".
  - The confidence threshold is documented only for MMGD import.
  - Exemplar details are deferred to `examples/grounding/yoloe/README.md`, `examples/counting/geco/README.md` and `examples/grounding/sam3/README.md`.

  Source: [X-AnyLabeling user guide](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/user_guide.md)
- Roboflow Box Prompting is the same idea within one image ("draw examples… finds all other instances"). — [Roboflow docs](https://docs.roboflow.com/annotate/ai-labeling)
- CVAT SAM 3 combines label text with one clicked example, within one image. — [CVAT](https://www.cvat.ai/resources/changelog/sam3-text-prompts)

### Inferences
- These are the design choices across tools:
  - Same-image vs cross-image search.
  - Text + exemplar fusion (CVAT SAM 3, T-Rex2) vs pure exemplar (our OWLv2 image-conditioned query).
  - Saved reusable prompts. T-Rex2/DINO-X "customized prompts" hints at this, but no product doc confirms persistence across projects.
- Our app does not combine text and exemplar into one query. Fusing them would match CVAT SAM 3 and T-Rex2.

### Gaps
- No primary trexlabel.com doc on batch limits, thresholds or saved prompts.
- X-AnyLabeling per-model READMEs were not fetched (budget).

## Q4. Published measurements of time saved

### Takeaway
Independent studies show 1.25x to about 6x speedups for SAM-assisted masks vs polygons. The gain depends heavily on the baseline, the object type, and whether automatic mask generation or propagation is used. One vendor field report (Segments.ai) found that SAM edge cleanup could double time. No vendor publishes a controlled protocol.

### Cited Findings
- **ARAMSAM** (Frontiers in AI, published 2026-01-22):
  - Setup: 14 agricultural experts annotating maize kernels.
  - Speed: polygon 9.7 s/mask, SAM 1 2.1 s/mask, SAM 2 2.6 s/mask on the first image. SAM 2 reached 1.6 s/mask on second images with mask propagation.
  - Speedups: about 4.6x (SAM 1), about 3.7x (SAM 2), about 6.1x for SAM 2 on sequences. ANOVA p<0.001.
  - Automatic mask generation (AMG) supplied about 95% of chosen masks.
  - Not measured: IoU and click counts.

  Source: [Oehme et al., Frontiers in AI](https://www.frontiersin.org/articles/10.3389/frai.2025.1748468/full)
- SAM for medical images: 3 doctors using box prompts were about 25% faster. — [arXiv 2304.14660](https://arxiv.org/pdf/2304.14660)
- HQ-SAM web polygon tool: 20 volunteers, median 1.5x speedup. — [SBSI paper](https://sol.sbc.org.br/index.php/sbsi/article/download/34326/34117) (from a search snippet; not fully read)
- SAR avalanche SAM tool: 60.28% median speedup on 25 images, paired one-tailed t-test. — [arXiv 2601.01213](https://arxiv.org/pdf/2601.01213) (snippet only)
- Pre-SAM baseline for comparison: 4 annotators on 100 COCO images took 338 s with polygons vs 67 s with a collaborative assistant, 5x. — [arXiv 1906.06798](https://arxiv.org/pdf/1906.06798)
- Negative result: SAM hover-click edge cleanup "almost doubled" time vs Superpixel/Autosegment (Segments.ai, 2023). — [Segments.ai](https://segments.ai/?p=3180)
- The earlier note already covers the SAM paper, the V7 "10x" claim and the AWS "70%" claim.

### Inferences
- Our effort logging (time and clicks per mode, AI vs manual) can reproduce the ARAMSAM-style s/mask comparison.
- To beat ARAMSAM, also log IoU vs a reference and clicks, which ARAMSAM omitted.
- Report the cleanup and edit time on AI proposals separately, because of the Segments.ai finding.

### Gaps
- No published timing study for text-prompt or exemplar auto-labeling (OWLv2, SAM 3 PCS, T-Rex) found.
- No timing study for detector auto-suggest with accept/reject found.

## Q5. What our app lacks vs industry, and what it has that is uncommon

### Takeaway
- Lacks: video tracking, per-class thresholds and size filters, feedback-driven re-runs, AI-flagged label-error QA, text+exemplar fused prompts, and retraining your own model.
- Uncommon:
  - Cross-image exemplar search with a first-image gate.
  - Saved exemplar patterns reused across projects without training.
  - Built-in AI-vs-manual effort logging.
  - Uncertainty "label these next" in a free single-user tool. Label Studio gates automatic ordering to Enterprise.
  - Guaranteed non-overlapping outlines.

### Cited Findings (basis)
- Video tracking is in CVAT, Label Studio, Encord, V7, X-AnyLabeling, T-Rex Label and Segments.ai. — sources in Q1
- Per-class threshold, size filter and FP/miss feedback loop are in Roboflow. — [Roboflow](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)
- Label-vs-prediction error detection, duplicate and outlier metrics are in Encord. — [Encord](https://docs.encord.com/solutions-documentation/applied-ai/annotation-and-curation)
- Text + click exemplar fusion is in CVAT SAM 3 and T-Rex2/DINO-X. — [CVAT](https://www.cvat.ai/resources/changelog/sam3-text-prompts); [T-Rex2](https://arxiv.org/html/2403.14610v1)
- Active-learning ordering is Enterprise-only in Label Studio. — [HumanSignal](https://docs.humansignal.com/guide/active_learning)
- Cross-image exemplar search is only in T-Rex Label and Roboflow Label by Example (up to 10 images). — [Product Hunt](https://www.producthunt.com/products/t-rex-label/launches/ai-auto-labeling-by-t-rex-label); [Roboflow](https://docs.roboflow.com/annotate/ai-labeling/automated-annotation-with-autodistill)

### Inferences
**Lacks, ranked by value/effort for a single-GPU image-only app**
1. Per-class confidence thresholds plus a min/max size filter on suggestions. Cheap; Roboflow has them.
2. "Flag missed object", which adds the missed object as a new exemplar and reruns find-alike. This mirrors Roboflow Label by Example and the feedback loop.
3. Label health check:
   - Flag human labels where the detector or OWLv2 strongly disagrees (Encord-style).
   - Flag per-class outliers by box size, aspect ratio or embedding distance.
   - Flag near-duplicate images.
4. Text + exemplar fused query. OWLv2 supports both a text query and an image query, so they could be combined. This is our inference, not a vendor claim.
5. "Compare models" on labeled images, giving F1 per detector or threshold. A Roboflow-style preview to justify the auto-accept threshold.
6. Video propagation and retraining are out of scope. Retraining contradicts the no-training design.

**Uncommon strengths to highlight**
- Cross-image find-alike with a check-first-image gate.
- A persistent exemplar pattern library across projects.
- Per-mode effort and AI-vs-manual logging. No vendor exposes it, and ARAMSAM-style studies need it.
- Free uncertainty ordering.
- Pixel-exclusive outlines.
- A merged 3-detector vocabulary (601+80+4585 classes) with Yes/Rename/No.

### Gaps
- Whether SuperAnnotate, Labelbox or V7 have cross-image exemplar search or saved prompts was not confirmed. "Uncommon" means "not found in the sources fetched", not proven absent.
