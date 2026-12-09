"""
Shared model code for the web app (app.py) and the folder tool (triage_folder.py).

The default model is v3 (best_v3_wild.pkl): v2 retrained with wild photos from
fishing apps, iNaturalist and reports, plus labelled healthy iNaturalist photos.
Set the MODEL_PATH environment variable to use another exported fastai model,
for example best_v2_model.pkl. The tier cut-offs below were set for v3.

The species check (best_species.pkl, optional) names the most likely of six
species: brown, black and yellow bullhead, channel catfish, burbot and
brindled madtom. It never hides a photo: the melanoma score is shown for every
photo, with a note when the fish looks like, or might be, a channel catfish,
burbot or madtom.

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

# Species check (optional): which of six species the photo most likely shows.
# If the model file is missing, the app runs without it.
SPECIES_MODEL_PATH = os.environ.get("SPECIES_MODEL_PATH", os.path.join(HERE, "best_species.pkl"))
SPECIES_NAMES = {
    "brown_bullhead": "Brown bullhead",
    "black_bullhead": "Black bullhead",
    "yellow_bullhead": "Yellow bullhead",
    "channel_catfish": "Channel catfish",
    "burbot": "Burbot",
    "brindled_madtom": "Brindled madtom",
}
# A bullhead species (brown, black or yellow) is named only from this probability; below it the
# label says "Bullhead, species unclear" and gives the three shares. The three are hard to tell
# apart in photos: from 0.8, about three in four of the species named were right (REPORT.md).
SPECIES_MIN_CONFIDENCE = 0.8
species_learn = load_learner(SPECIES_MODEL_PATH) if os.path.exists(SPECIES_MODEL_PATH) else None
if species_learn is not None:
    species_learn.model.eval()
SPECIES_ENABLED = species_learn is not None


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


def species_probs(img):
    """Average species probabilities over the four views, highest first.

    Returns [] when the species model is not installed.
    """
    if species_learn is None:
        return []
    vocab = list(species_learn.dls.vocab)
    total = np.zeros(len(vocab))
    for view in tta_views(img):
        _, _, p = species_learn.predict(np.array(view))
        total += p.numpy()
    total /= 4
    return sorted(zip(vocab, total.tolist()), key=lambda kv: kv[1], reverse=True)


BULLHEADS = ("brown_bullhead", "black_bullhead", "yellow_bullhead")
# Thresholds, set from the round 4 tests (REPORT.md), so provisional:
BULLHEAD_MIN_CONFIDENCE = 0.6  # call it a bullhead when the three bullheads together reach this
OTHER_MIN_CONFIDENCE = 0.9     # say it looks like a channel catfish, burbot or madtom only from here


def call_species(probs):
    """Turn species probabilities (highest first) into what the app reports.

    The broad group comes first, because the model tells bullheads from channel catfish, burbot and
    madtoms much better than it tells brown, black and yellow bullhead apart. Melanoma's dark
    blotches can also make a bullhead look like one of the spotted species, so another species is
    only named when the model is very sure, and the note says to check. When the answer is
    "species unclear", a spotted species is one of the two answers, so that gets a note too.

    species:    a species' slug, "bullhead_unclear" (a bullhead, but not sure which) or "unclear"
    confidence: the probability behind that answer (for a bullhead, the three bullheads summed)
    label:      words for people, for example "Brown bullhead (92%)"
    note:       a caveat for the melanoma score, or ""
    """
    p = dict(probs)
    name = lambda s: SPECIES_NAMES.get(s, s)
    bullhead = sum(p.get(s, 0.0) for s in BULLHEADS)
    others = sorted(((s, v) for s, v in p.items() if s not in BULLHEADS), key=lambda kv: kv[1], reverse=True)
    if bullhead >= BULLHEAD_MIN_CONFIDENCE:
        best = max(BULLHEADS, key=lambda s: p.get(s, 0.0))
        if p.get(best, 0.0) >= SPECIES_MIN_CONFIDENCE:
            return {"species": best, "confidence": p[best], "label": f"{name(best)} ({p[best]:.0%})", "note": ""}
        ranked = sorted(BULLHEADS, key=lambda s: p.get(s, 0.0), reverse=True)
        shares = ", ".join(f"{name(s).split()[0].lower()} {p.get(s, 0.0):.0%}" for s in ranked)
        return {"species": "bullhead_unclear", "confidence": bullhead,
                "label": f"Bullhead, species unclear ({shares})", "note": ""}
    if others and others[0][1] >= OTHER_MIN_CONFIDENCE:
        s, v = others[0]
        return {"species": s, "confidence": v, "label": f"{name(s)} ({v:.0%})",
                "note": f"This looks like a {name(s).lower()}, a species with natural spots or mottling. The "
                        "melanoma score has only been tested on bullheads, so treat it as a rough guide. Dark "
                        "patches from melanoma can also make a bullhead look like this species, so please "
                        "check the species yourself."}
    top = others[0] if others and others[0][1] > bullhead else ("bullhead", bullhead)
    alt = ("bullhead", bullhead) if top[0] != "bullhead" else (others[0] if others else ("", 0.0))
    nm = lambda s: "bullhead" if s == "bullhead" else name(s).lower()
    # Not sure enough to call it a bullhead, so a spotted species is one of the two answers. Without
    # this note, about half of the channel catfish, burbot and madtoms got no caution (REPORT.md, round 5).
    spotted = nm(top[0] if top[0] != "bullhead" else alt[0])
    note = (f"The species check can't tell whether this is a bullhead or a {spotted}. If it is a {spotted}, "
            "a species with natural spots or mottling, treat the melanoma score as a rough guide, as it has only "
            "been tested on bullheads. Dark patches from melanoma can also make a bullhead look spotted, so "
            "please check the species yourself.") if others else ""
    return {"species": "unclear", "confidence": top[1],
            "label": f"Species unclear: {nm(top[0])} ({top[1]:.0%}) or {nm(alt[0])} ({alt[1]:.0%})", "note": note}


def species_call(img):
    """The species check's answer for a photo (see call_species), or None without the species model."""
    probs = species_probs(img)
    return call_species(probs) if probs else None


def check(img):
    """Everything the app reports for one photo (without the heatmap)."""
    score = diseased_score(img)
    out = {"score": score, "tier": tier(score)}
    sp = species_call(img)
    if sp:
        out.update(species=sp["species"], species_label=sp["label"], species_confidence=sp["confidence"],
                   species_note=sp["note"])
    return out
