# Report preparation

Checklist and material map for the final report (deadline Mon 30 Nov 2026, 23:59).

## 1. Suggested structure

| # | Section | Main sources |
|---|---|---|
| 1 | Introduction and task: general-purpose AI-assisted annotation | Professor's brief and email (28 Nov), `rules.md` scope table |
| 2 | Related work and industry comparison | `reports/AI image annotation landscape.md`, `reports/Annotation detection quality and robustness.md` |
| 3 | System design: frontend / backend / models, data model, export | `README.md`, `models/README.md`, diaries 24-27 Nov |
| 4 | AI assistance: what each model does and why | Section 4 below |
| 5 | The human-in-the-loop workflow | Diary 29 Nov (review flow, eraser, grow, extend, rename, History) |
| 6 | Learning without training | Diary 29 Nov: saved patterns, learning from answers, rejected spots |
| 7 | Evaluation: effort study, AI scorecard, latency, per-domain results | Stats page, `events.csv`, scorecard JSON, Datalab screenshots |
| 8 | Limitations and failure cases | Section 6 below |
| 9 | Conclusion and future work | Research report "future work" list |
| - | References | Section 5 below |

## 2. Evidence to capture on Datalab (before writing section 7)

- [ ] One project per domain, 2-3 images each:
  - street (skyline);
  - medical (chest X-ray, MRI, blood smear);
  - microscopy (worm);
  - animals;
  - products / desk;
  - aerial (failure case).
- [ ] Screenshots per domain: AI suggestions, the corrected result, Magic select outline.
- [ ] Find alike: one marked object → the check-first step → marks on other images.
- [ ] Saved pattern: ★ in project A, suggested in project B.
- [ ] Learning from answers: the "Learned from your answers" box after a few No answers, before
      and after "Look again".
- [ ] Extend a mark (double-tap, tap the missing part) and the History panel.
- [ ] Effort study: the same images labeled once **Manual** and once **AI-assisted** (separate
      sessions). Then export `events.csv` and the scorecard JSON, and screenshot the stats page.
- [ ] Model latency table from the stats page (server-side, ms).

## 3. Numbers to report (from the app, not estimates)

- Median time per object, clicks per object: manual vs AI-assisted (stats page).
- AI scorecard: kept / fixed / removed / drawn by user, precision, recall per label.
- Model quality (stats page): mAP@0.5 of the AI's suggestions and mean IoU of accepted AI boxes vs the
  user's final labels; per-label AP; the failure-case images. Only suggestions logged with their box
  count (from 29 Nov evening on), so label a fresh set on Datalab for the report.
- Accept rate of suggestions over a session (should rise as learning kicks in).
- Model latency per stage (SAM encoder / decoder, YOLO, OWLv2).
- Backend test suite: 58 tests (`./run.sh test`).

## 4. Models and what each one is for

| Model | Role | Why |
|---|---|---|
| SAM 2.1 tiny | Click / box → outline; extend a mark; refine | Class-agnostic: works in any domain |
| YOLOv8s Open Images V7 (601) + YOLO26n COCO (80) + YOLOE-11s prompt-free (4585) | Suggestions when an image opens | Broad coverage of everyday objects; merged, duplicates removed |
| OWLv2 base | Find alike (image example), find by name (text), saved patterns, suggestion vocabulary | Open vocabulary: works for classes no detector knows |

Wording to keep honest:
- "Learning from answers" is **online learning from feedback**, not reinforcement learning. No
  reward model is used and no weights change.
- The suggestion vocabulary is a **suggestion list** (an editable text file), not hard-coded
  labels. Nothing becomes a label without the user.
- Gains quoted from papers (prompt ensemble, several examples) were not measured on this app.

## 5. References to include

Copy the full table from `rules.md` (gitignored, so it is not in the repo). Minimum:

- SAM 2 (Ravi et al., 2024).
- Ultralytics YOLO / YOLOv8 / YOLO26 (AGPL-3.0).
- YOLOE (Wang et al., 2025).
- OWLv2 (Minderer et al., NeurIPS 2023).
- OWL-ViT (Minderer et al., ECCV 2022).
- CLIP (Radford et al., ICML 2021).
- Open Images (Kuznetsova et al., IJCV 2020).
- COCO (Lin et al., ECCV 2014).
- Uncertainty sampling (Settles, 2009).
- ONNX Runtime, FastAPI, SQLModel, OpenCV, NumPy, React, Konva, zustand, Tailwind CSS, Vite,
  Hugging Face tokenizers / transformers.
- Every test image used in a figure: source and licence (Wikimedia pages for the
  `test_dataset/` files; your own photos marked as such).

## 6. Limitations to state

- Aerial / satellite images: the detectors and OWLv2 learned from ground-level photos, so they
  produce false "boats".
- Medical images: no detector knows medical classes. OWLv2 is weak on X-ray and microscopy;
  SAM outlines and examples (find alike, ★) are the working path. MedSAM is future work.
- Very small objects in large photos: no tiling (SAHI is future work).
- Scan-once memory is per browser.
- Learning is per label, not per detector.
- Thresholds were set by hand and checked on a small set of images only.
- Video tracking is out of scope (images only).

## 7. Repository hygiene before submission

- [ ] Decide whether these tracked personal files stay in the repo: `cmd.txt`, `plan.md`,
      `review/` (screenshot), `test_dataset/` (needs licence notes).
- [ ] `diary/` and `session_context.md` are gitignored (private notes). Copy what the report
      needs from them.
- [ ] Push the revert tag only if wanted: `git push origin 26WQ500-B`.
- [ ] Final `./run.sh test` and one full run on Datalab after the last pull.
