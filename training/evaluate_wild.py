"""Measure a fastai bullhead classifier on the wild-photo set.

Reports, for the images listed in metadata.csv:
  * sensitivity on the 'diseased' photos (all of them, and the held-out test_wild split),
    with a Wilson 95% interval per image and a bootstrap interval that resamples
    photographer groups (photos from one angler are not independent);
  * the flag rate on 'healthy' photos (false-positive rate);
  * the flag rate in each held-out differential bin (AOC tumours, piebalds, dead fish...).

Optionally scores an extra folder of labelled photos (for example the iNaturalist
brown bullhead harvest) so precision can be estimated:
    --extra-dir harvest_bbh/images --extra-labels harvest_bbh/labels.csv
labels.csv needs two columns: filename,label   with label = diseased / healthy / unclear

Usage (same venv as the Flask app: fastai==2.7.19):
    python evaluate_wild.py --model ../app/best_v2_model.pkl --data bullhead_wild_photos --tta
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def group_bootstrap(df, col, groups, reps=5000, seed=1):
    """Percentile interval for the mean of `col`, resampling whole groups."""
    rng = random.Random(seed)
    by = {g: d[col].to_numpy() for g, d in df.groupby(groups)}
    keys = list(by)
    stats = []
    for _ in range(reps):
        pick = [by[rng.choice(keys)] for _ in keys]
        v = np.concatenate(pick)
        stats.append(v.mean())
    return np.percentile(stats, [2.5, 97.5])


def beside(path, prefix):
    """summary_/extra_ file next to --out, so --out may include a folder."""
    d, f = os.path.split(path)
    return os.path.join(d, prefix + f)


def tta_views(img):
    # the same four views the Flask app averages: original, mirror, +10 and -10 degrees
    return [img, ImageOps.mirror(img),
            img.rotate(10, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
            img.rotate(-10, resample=Image.BILINEAR, fillcolor=(0, 0, 0))]


def p_diseased(learn, path, use_tta, idx):
    img = Image.open(path).convert("RGB")
    views = tta_views(img) if use_tta else [img]
    probs = []
    for v in views:
        _, _, pr = learn.predict(np.array(v))
        probs.append(float(pr[idx]))
    return float(np.mean(probs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="the bullhead_wild_photos folder")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5, help="P(diseased) at or above which a photo counts as flagged")
    ap.add_argument("--extra-dir")
    ap.add_argument("--extra-labels")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()

    from fastai.vision.all import load_learner  # imported here so --help works without fastai
    learn = load_learner(a.model, cpu=True)
    vocab = [str(v) for v in learn.dls.vocab]
    idx = [v.lower() for v in vocab].index("diseased")
    print("model classes:", vocab)

    meta = pd.read_csv(os.path.join(a.data, "metadata.csv"))
    meta = meta[meta.split != "duplicate"].copy()
    meta["path"] = [os.path.join(a.data, "images", f"{i}.jpg") for i in meta.img_id]
    meta["p_diseased"] = [p_diseased(learn, p, a.tta, idx) for p in meta.path]
    meta["flagged"] = (meta.p_diseased >= a.threshold).astype(int)

    rows = []
    def report(name, d, label):
        k, n = int(d.flagged.sum()), len(d)
        lo, hi = wilson(k, n)
        glo, ghi = group_bootstrap(d, "flagged", "group") if d.group.nunique() > 1 else (np.nan, np.nan)
        rows.append(dict(subset=name, measure=label, flagged=k, n=n, rate=k / n if n else np.nan,
                         wilson_lo=lo, wilson_hi=hi, groups=d.group.nunique(), group_boot_lo=glo, group_boot_hi=ghi))

    dis = meta[meta.klass == "diseased"]
    report("diseased, all", dis, "sensitivity")
    report("diseased, test_wild", dis[dis.split == "test_wild"], "sensitivity")
    for t in ["A", "B", "C"]:
        report(f"diseased, tier {t}", dis[dis.tier == t], "sensitivity")
    hea = meta[meta.klass == "healthy"]
    if len(hea):
        report("healthy (in folder)", hea, "false-positive rate")
    for b, d in meta[meta.klass == "held_out_differential"].groupby("bin"):
        report(f"differential: {b}", d, "flag rate")

    if a.extra_dir and a.extra_labels:
        ex = pd.read_csv(a.extra_labels)
        ex["path"] = [os.path.join(a.extra_dir, f) for f in ex.filename]
        ex["group"] = ex.get("group", ex.filename)
        ex["p_diseased"] = [p_diseased(learn, p, a.tta, idx) for p in ex.path]
        ex["flagged"] = (ex.p_diseased >= a.threshold).astype(int)
        for lab, d in ex.groupby("label"):
            report(f"extra: {lab}", d, "sensitivity" if lab == "diseased" else "flag rate")
        ex.to_csv(beside(a.out, "extra_"), index=False)
        # precision needs a realistic mix; report it from the labelled extra set only
        tp = int(ex[(ex.label == "diseased")].flagged.sum())
        fp = int(ex[(ex.label == "healthy")].flagged.sum())
        # with no diseased photos in the extra set, a precision here would read 0 and mean nothing
        if (ex.label == "diseased").any() and tp + fp:
            lo, hi = wilson(tp, tp + fp)
            rows.append(dict(subset="extra: all labelled", measure="precision", flagged=tp + fp, n=tp + fp,
                             rate=tp / (tp + fp), wilson_lo=lo, wilson_hi=hi))

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    meta.drop(columns=["path"]).to_csv(a.out, index=False)
    res.to_csv(beside(a.out, "summary_"), index=False)


if __name__ == "__main__":
    main()
