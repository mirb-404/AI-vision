# FlowMark

A web app for labeling images with AI assistance. Upload images, then draw boxes and polygons. **SAM 2.1** turns a click or a box into a mask, and **YOLO** pre-labels boxes that you accept or reject. **OWLv2** finds every object like one you marked, or every object matching a typed name. One **Export** button downloads a dataset zip with **COCO JSON**, **YOLO** and **Pascal VOC** labels, so it works with any training tool. Every action is logged, so the app can measure how much time the AI saves compared with manual labeling.

**General purpose.** The app does not assume a dataset or a domain:

- **Any image:** street scenes, medical scans, products, documents, animals. Uploads accept JPEG, PNG, WEBP, BMP, TIFF and GIF. 16-bit scans are contrast-stretched to 8-bit for display.
- **Your labels:** every project has its own label set, created by the user. No label is hard-coded. The AI only adds objects on its own into labels you created; a suggestion with a new name waits for your "Yes".
- **AI that generalizes:**
  - SAM outlines any object in any image (no classes);
  - OWLv2 finds every object like one you marked, or every object matching a label name you typed, including classes no detector was trained on;
  - the YOLO detectors add fast suggestions for everyday objects;
  - `training/` fine-tunes the detector on labels made in the app.

## Repository layout

```
frontend/   React + TypeScript + Tailwind (Vite), canvas via react-konva
backend/    FastAPI + SQLite REST API; ONNX inference code in backend/app/inference/
report_api/ read-only data interface for writing the report (mounted at /report)
models/     export scripts + weights/ folder (weights are git-ignored, produced on Linux)
training/   YOLO fine-tuning experiments + data-engine round report
evaluation/ Magic select (SAM) click benchmark: NoC@85/90, mIoU per click
samples/    sample images for trying the app
plan.md     project plan
```

## Run on Linux without Docker (one command)

```bash
./run.sh            # first run: venvs, model export, Node 22 via nvm if needed, UI build; then serves UI + API on :8000
```

`run.sh` skips every step that is already done, so later runs start in seconds. Other modes:
- `./run.sh dev`: hot-reload dev servers
- `./run.sh setup`: set up only, don't start
- `./run.sh check [img]`: smoke-test the models
- `./run.sh test`: run the backend tests

On a GPU machine it uses `onnxruntime-gpu` automatically. It binds to `127.0.0.1` by default because the app has no login. Open it through a tunnel:
- **JupyterHub:** `https://<hub>/user/<name>/proxy/8000/`. The script prints the exact path. This needs `jupyter-server-proxy`.
- **VS Code / SSH:** forward port 8000.

## Run with Docker (one command)

```bash
docker compose up --build        # http://localhost:8080
```

Without model weights the app still runs: manual labeling and export work, and the AI buttons show "unavailable". To enable AI, export the weights on the Linux machine first. See [models/README.md](models/README.md).

GPU (NVIDIA Container Toolkit needed):
```bash
ORT_PACKAGE=onnxruntime-gpu docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Develop without Docker

```bash
# backend (Python 3.11+)
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt onnxruntime
uvicorn app.main:app --reload --port 8000
pytest                                               # API + post-processing tests, no weights needed

# frontend
cd frontend
npm install
npm run dev                                          # http://localhost:5173, proxies /api to :8000
```

Data (SQLite DB and uploaded images) goes to `./data/`. Change the location with the `DATA_DIR` env var.

## Workflow

1. Create a project and add labels. Auto-label merges two detectors: YOLOv8s trained on Open Images V7 (601 classes, e.g. Man, Human face, Helmet, Footwear) and YOLO26n on COCO (80 classes, fills in what the first misses), plus YOLOE prompt-free (4585 names) so most images get marks even outside those lists; a wrong name is one rename. Matching names map automatically. Once a project has labels, the AI only suggests those. With **Exact outlines** on (default), SAM traces every AI label along the object's edge. Labels it does not know ("rhino", "scratch") are searched by name with OWLv2, so suggestions work for custom labels too.
2. Upload images by dragging them in or choosing files.
3. Choose **AI-assisted** or **Manual** mode and enter an optional participant id for the effort study.
4. Annotate:
   - **Box (B)**: drag a rectangle.
   - **Polygon (P)**: click to add points. Press Enter or click the first point to close.
   - **Smart (S)**: click an object for SAM. Right-click marks background. Drag to give a box. Press Enter to accept.
   - **Auto-label**: runs YOLO. Use the confidence slider, then accept (A) or reject (Del) each proposal, or all at once.
   - The ✦ button on a box refines it into a SAM mask.
   - **⤓ Image** downloads the current image as a JPEG with its annotations drawn on.
   - **⧉ Find alike**: after marking one object, the AI offers to mark every object of that kind. It marks the open image first and asks before repeating it on the other images.
   - **✦ Find by name**: type a name ("car", "helmet"); the AI marks every one in all images, also classes YOLO does not know.
   - **✦ Remove AI labels** (top right of the image) removes everything the AI added to this image, with Undo.
   - **Eraser** (E): tap a wrong mark to delete it. Fix the AI's few misses without redoing the rest.
   - **Grow a mark**: Shift + drag a box over a part a mark missed (e.g. the top of a building). The mark grows to cover it; outlines are traced again.
   - **No double marks**: the AI never marks an area that is already marked (same object under any label, or a piece of an object already marked with that label).
   - **One pixel, one object**: an AI outline never takes pixels another outline already owns, so a horse traced around its rider comes back without the rider. Suggestions are traced smallest first (the rider before the horse).
   - **Extend a mark (Magic select)**: double-tap a mark, tap the part it missed, ✓. SAM traces the part and it is merged into the same mark as one piece (gaps bridged), keeping its label.
   - **Learns from your answers (per project, no training)**: labels you keep saying No to get a stricter score bar, labels you always accept are marked by themselves, and a name you correct twice (Remote → game controller) arrives corrected. Applied right after each answer; "Learned from your answers" in the AI panel shows the rules, Reset forgets them.
   - **Scans each image once**: the assistant does not re-scan an image it already scanned or one marked done; "Look again" scans on demand.
   - **History** (right bar): every change on the image, newest first. An undo by mistake loses nothing: tap any step to go back to it (the jump is a new step, so it can be undone too).
   - **⊕ Find more here**: rescan only the open image for more of one marked object (find alike limited to this image). **✎ Rename** any mark; a new name becomes a label.
   - **★ Saved patterns**: tap ★ on a marked object and the AI remembers how it looks (its OWLv2 query embedding, no training). From then on it is suggested in every project, also objects no detector has a class for ("xbox"). Several examples per name; switch off per project, ✕ forgets one.
   - **Suggestion vocabulary**: OWLv2 also looks for ~100 extra names by itself (medical: cell, red blood cell, polyp, lesion, bone…; animals: snow leopard, red panda, penguin…), listed in the editable `backend/app/inference/vocabulary.txt`. Matches are only suggestions; a name becomes a label when the user says Yes. `VOCABULARY_FILE=""` turns it off.
5. Click **Mark done**, which moves you to the next image. Annotations autosave.
6. Optional: **Auto-label all images** on the project page runs YOLO over every image and saves the boxes as AI annotations. By default it skips images that already have annotations.
7. Export from the project page: one **Export dataset** zip (images once, plus `annotations.json` (COCO, keeps outlines), `labels/` + `data.yaml` (YOLO), `voc/Annotations/` (Pascal VOC) and a README), or **pictures with marks** (JPEGs for reports). **Label these next** asks the AI which new images it is least sure about (label those first before fine-tuning).
8. **Effort stats** shows seconds and clicks per object for each mode, the speed-up, proposal accept and edit rates, and model latency. The **AI scorecard** compares the AI's labels with your final labels (kept, fixed, removed, drawn by you; precision and recall). **Model quality** gives mAP@0.5 of all AI suggestions and the mean IoU of accepted AI boxes, both against your final checked labels (`backend/app/evaluation.py`), plus the **failure cases** (images where the AI did worst). **Evaluation for the report** lists what the submission asks for and where each item is. You can download the raw event CSV and the scorecard JSON.

The **?** button on the project and editor pages starts a guided tour that spotlights each control. The tour opens by itself on the first visit; press `?` in the editor to replay it.

## API

FastAPI docs: `http://localhost:8000/docs` (dev) or `http://localhost:8080/api/...` (docker).
Main routes: `/api/projects`, `/api/projects/{id}/images`, `/api/images/{id}/annotations`, `/api/images/{id}/segment`, `/api/images/{id}/detect`, `/api/projects/{id}/export?format=dataset|coco|yolo|voc|images` (default `dataset`), `/api/images/{id}/similar`, `/api/images/{id}/text-search`, `/api/projects/{id}/next-images`, `/api/projects/{id}/scorecard`, `/api/projects/{id}/auto-label`, `/api/images/{id}/rendered`, `/api/projects/{id}/stats`, `/api/projects/{id}/events.csv`.

## Report data interface (`report_api/`)

A small read-only API, kept outside the app code, that collects everything needed for writing the
report: app version, models, projects, images (with links), annotations, effort stats, model
quality (mAP@0.5, IoU), failure cases, learned rules, saved patterns and the effort log
(participants anonymised as P1, P2, ...). It is mounted at `/report` in the same process, so
`./run.sh` starts it and prints its URL. Delete the folder and nothing else changes.

| Endpoint | Content |
|---|---|
| `/report/summary.md` | everything in one Markdown page |
| `/report/overview` | version, models, AI status, totals |
| `/report/projects`, `/report/projects/{id}` | projects; one project with images, stats, scorecard, learned rules |
| `/report/projects/{id}/annotations`, `/report/projects/{id}/events` | raw annotations; effort log (`?kind=`) |
| `/report/patterns` | saved patterns |
| `/report/images/{id}/side-by-side.jpg` | report figure: original next to the FlowMark annotations, with captions |
| `/report/projects/{id}/figures.zip` | those figures for a whole project, failure cases first (`?limit=12`) |

Set `REPORT_API_TOKEN=...` before `./run.sh` to require `?token=...` (recommended when the app is
reachable through a public tunnel).

## Models and citations

See [models/README.md](models/README.md). In short: SAM 2.1 (Apache-2.0), YOLO and YOLOE by Ultralytics (AGPL-3.0), OWLv2 (Apache-2.0), ONNX Runtime (MIT), Hugging Face tokenizers (Apache-2.0), Archivo (Omnibus-Type) and Fraunces (Undercase Type) fonts (SIL OFL 1.1, via Fontsource). The UI, data model, export and effort logging are written from scratch. No existing annotation tool is forked or wrapped.
