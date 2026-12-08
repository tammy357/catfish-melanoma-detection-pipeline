"""
Shared model code for the web app (app.py) and the folder tool (triage_folder.py).

The default model is v3 (best_v3_wild.pkl): v2 retrained with wild photos from
fishing apps, iNaturalist and reports, plus labelled healthy iNaturalist photos.
Set the MODEL_PATH environment variable to use another exported fastai model,
for example best_v2_model.pkl. The tier cut-offs below were set for v3.

Every photo is scored as the average of four views (original, mirror image,
rotated +10 and -10 degrees), exactly as in the evaluation reported in
REPORT.md, so the app's scores match the tested ones.
"""

import os

import numpy as np
from PIL import Image, ImageOps
from fastai.vision.all import load_learner

try:  # iPhone photos (.HEIC) open only with pillow-heif installed
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "best_v3_wild.pkl"))

# Triage tiers on the model's diseased score (0 to 1).
#   LIKELY:   0.5 and above, the model's own decision point.
#   POSSIBLE: from 0.25. On the held-out test photos this added 3 of 31
#             diseased fish for 5 more of 127 healthy photos to look at. The
#             cut-off was read from those same photos, so treat it as provisional.
LIKELY_THRESHOLD = 0.5
POSSIBLE_THRESHOLD = 0.25

TIERS = {
    "likely": "Likely signs of melanoma: please review",
    "possible": "Possible signs: worth a look",
    "none": "No signs detected",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
if HEIC_SUPPORTED:
    IMAGE_EXTENSIONS |= {".heic", ".heif"}

learn = load_learner(MODEL_PATH)
learn.model.eval()
DISEASED_IDX = list(learn.dls.vocab).index("Diseased")


def open_image(source):
    """Open a photo from a path or file-like object, upright and in RGB.

    Phone photos often store their rotation as an EXIF tag; applying it keeps
    the fish the right way up, as it was in the evaluation photos.
    """
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def tta_views(img):
    """The four views averaged for every score."""
    return [
        img,
        ImageOps.mirror(img),
        img.rotate(10, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
        img.rotate(-10, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
    ]


def diseased_score(img):
    """Average diseased probability over the four views (0 to 1)."""
    probs = []
    for view in tta_views(img):
        _, _, p = learn.predict(np.array(view))
        probs.append(float(p[DISEASED_IDX]))
    return float(np.mean(probs))


def tier(score):
    if score >= LIKELY_THRESHOLD:
        return "likely"
    if score >= POSSIBLE_THRESHOLD:
        return "possible"
    return "none"
