"""Suggestion vocabulary: OWLv2 looks for a list of extra names (medical, animals) in every image.

The YOLO detectors only know their training classes, so a blood smear or a snow leopard got no
suggestion at all. OWLv2 is open-vocabulary: each name in inference/vocabulary.txt becomes a text
query. No training, no new model. Matches are suggestions only (the user says Yes, Rename or No),
so the project's labels are still the user's own; the list is a plain text file anyone can edit.
"""

from pathlib import Path

import numpy as np

from . import owl as owl_lib

VOCAB_STRICTNESS = 1.0  # strictest text cut-off: unasked-for names must be clear matches
PER_NAME = 3            # at most this many boxes per name and image
MAX_BOXES = 30          # and this many in total
SCORE_FLOOR = 0.4       # shown score at the cut-off (visible as a question, never auto-added)
SCORE_TOP = 0.6         # raw text score shown as 1.0


def load_names(path: Path | None) -> list[str]:
    """Names from the vocabulary file: one per line, "#" comments and blank lines skipped."""
    if path is None or not path.is_file():
        return []
    names, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    return names


def shown_score(raw: float, threshold: float) -> float:
    frac = (raw - threshold) / max(SCORE_TOP - threshold, 1e-6)
    return float(SCORE_FLOOR + (1.0 - SCORE_FLOOR) * np.clip(frac, 0.0, 1.0))


def detect(patches: dict[str, np.ndarray], names: list[str], encode) -> tuple[list[dict], float]:
    """Boxes for vocabulary names in one image (xyxy pixels in patches["boxes"]).

    encode(name) -> (unit query, ms) is the OWLv2 text encoder (cached per name). All names are
    scored in one matrix product; only names with a patch above the cut-off get NMS.
    Returns ([{label, score, box_xyxy}], ms).
    """
    if not names:
        return [], 0.0
    ms = 0.0
    queries = []
    for name in names:
        q, t = encode(name)
        queries.append(q)
        ms += t
    q = np.stack(queries)  # (names, D)
    logits = (patches["class_embeds"] @ q.T + patches["logit_shift"][:, None]) * patches["logit_scale"][:, None]
    scores = 1.0 / (1.0 + np.exp(-logits))  # (patches, names)
    threshold = owl_lib.text_threshold(VOCAB_STRICTNESS)
    out = []
    for k in np.nonzero(scores.max(axis=0) >= threshold)[0]:
        for xyxy, raw in owl_lib.detect_like(patches, q[k], threshold)[:PER_NAME]:
            out.append({"label": names[k], "score": shown_score(raw, threshold), "box_xyxy": xyxy})
    out.sort(key=lambda d: -d["score"])
    return out[:MAX_BOXES], ms
