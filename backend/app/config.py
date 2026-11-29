"""Runtime configuration, read from environment variables.

Defaults suit a local run from the repo root; docker-compose overrides them.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR", REPO_ROOT / "data"))
IMAGES_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "annotator.db"

# Model weights live outside the backend (see models/README.md).
MODELS_DIR = Path(os.getenv("MODELS_DIR", REPO_ROOT / "models" / "weights"))
SAM_ENCODER = MODELS_DIR / os.getenv("SAM_ENCODER", "sam_encoder.onnx")
SAM_DECODER = MODELS_DIR / os.getenv("SAM_DECODER", "sam_decoder.onnx")
# "sam2": SAM 2.x export (square 1024x1024 resize).
# "sam1": SAM v1 / MobileSAM export (longest side 1024, zero padding).
SAM_VARIANT = os.getenv("SAM_VARIANT", "sam2")
# Auto-label detector (run.sh default: YOLOv8s Open Images V7, 601 classes).
YOLO_MODEL = MODELS_DIR / os.getenv("YOLO_MODEL", "yolo.onnx")
# Extra detectors merged with the first, comma-separated; missing files are skipped.
# run.sh defaults: YOLO26n COCO (80 classes, finds what the broad model misses) and
# YOLOE-11s prompt-free (4585 classes, names almost anything). "" = main detector only.
YOLO_EXTRA_MODELS = [MODELS_DIR / n.strip()
                     for n in os.getenv("YOLO_EXTRA_MODEL", "yolo_coco.onnx,yolo_open.onnx").split(",") if n.strip()]
# OWLv2 image-guided detection for "find alike objects" (models/export_owlv2.py).
OWL_MODEL = MODELS_DIR / os.getenv("OWL_MODEL", "owlv2.onnx")
# OWLv2 text tower + CLIP tokenizer for "find by name" (type "car", the AI marks every car).
OWL_TEXT_MODEL = MODELS_DIR / os.getenv("OWL_TEXT_MODEL", "owlv2_text.onnx")
OWL_TOKENIZER = MODELS_DIR / os.getenv("OWL_TOKENIZER", "owlv2_tokenizer.json")

# Suggestion vocabulary searched by OWLv2 text queries on every image (medical, animal names...).
# One name per line; "" turns it off. Suggestions only: the user confirms each one.
_vocab = os.getenv("VOCABULARY_FILE", str(Path(__file__).resolve().parent / "inference" / "vocabulary.txt"))
VOCABULARY_FILE = Path(_vocab) if _vocab else None

# Comma-separated ONNX Runtime providers, tried in order.
ORT_PROVIDERS = [p.strip() for p in os.getenv("ORT_PROVIDERS", "CPUExecutionProvider").split(",") if p.strip()]

# Number of SAM image embeddings kept in memory.
EMBED_CACHE_SIZE = int(os.getenv("EMBED_CACHE_SIZE", "8"))

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

# Built frontend (frontend/dist). Served at "/" when it exists, so one port serves UI + API.
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"))

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
