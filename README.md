# FlowMark

AI-assisted image annotation for **any kind of image**, with **your own labels**. Three detectors
suggest objects, **SAM 2.1** turns a tap or box into an exact outline, and **OWLv2** finds "more like
this" from one example or a typed name. You answer Yes / Rename / No; the app learns from your answers
per project, without retraining. One click exports **COCO**, **YOLO** and **Pascal VOC**.

![Desk photo: FlowMark marked controller, keyboard, mouse and speaker by itself](docs/images/desk.jpg)

| | |
|---|---|
| ![Animals](docs/images/animals.jpg) | ![Medical](docs/images/medical.jpg) |
| **Animals:** zebra outlined by the AI (97 %) | **Medical:** spine in an MRI, one tap of Magic select (no detector knows it) |
| ![Document](docs/images/document.jpg) | ![Indoor](docs/images/indoor.jpg) |
| **Document:** table, stamp, signature, logo | **Indoor scene:** 22 AI labels |

## Results (demo project, 81 images, 68 objects)

| | |
|---|---|
| AI labels kept | **94.1 %** (64 of 68) |
| Accepted AI box vs. corrected box | mIoU **0.847** |
| AI suggestions vs. final labels | **52.3 %** mAP@0.5 |
| Time per object (median) | **2.7 s**, 0 clicks on the image |
| vs. drawing a box by hand (34.5 s, Papadopoulos et al. 2017) | about **12.8x** faster (estimate) |

The reference is my own checked labels, not an independent ground truth.

## Run

Needs Python 3.11+ and Node 20+. First run sets up everything (venvs, model export, UI build);
later runs start in seconds. Opens on `http://localhost:8000`.

```bash
./run.sh            # Linux / macOS   (modes: dev | setup | check [img] | test | datalab)
.\run.ps1           # Windows         (modes: dev | setup | check [img] | test)
```

- `SKIP_MODELS=1`: no model export; manual labeling and export still work.
- An NVIDIA GPU is used automatically (`FORCE_CPU=1` to turn off).
- Binds to `127.0.0.1`: the app has no login.
- `./run.sh datalab` (Linux): tests, demo project and a public Cloudflare tunnel.

## Layout

```
frontend/    React + TypeScript (Vite), canvas via react-konva
backend/     FastAPI + SQLite API; ONNX inference in backend/app/inference/
models/      export scripts; weights/ (git-ignored)
report_api/  read-only report data at /report (REPORT_API_TOKEN to lock it)
evaluation/  SAM click benchmark (NoC@85/90)      training/  YOLO fine-tuning experiments
```

## Models and citations

SAM 2.1 (Meta, Apache-2.0) · YOLOv8 Open Images V7, YOLO26 COCO, YOLOE prompt-free (Ultralytics,
AGPL-3.0) · OWLv2 (Google, Apache-2.0) · ONNX Runtime (MIT) · Hugging Face tokenizers (Apache-2.0).
Full list with papers and licences: [models/README.md](models/README.md).
Example images: COCO val2017 (CC BY 4.0 annotations, Flickr images), an MRI from Wikimedia Commons
(`MRI_of_scoliosis,_case_02._4.png`), and my own photos and a self-made invoice.

The app (UI, data model, export, effort logging) is written from scratch; no annotation tool is
forked or wrapped.
