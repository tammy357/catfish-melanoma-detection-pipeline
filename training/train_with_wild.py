"""Fine-tune the bullhead classifier with the wild photos, keeping the wild test set untouched.

Run where the lab images live (Colab with Drive mounted, or the Mac). Check the inputs first:

    python train_with_wild.py --lab /content/drive/MyDrive/catfish_project/catfish_data_cropped_v2 \
        --wild bullhead_wild_photos --neg-dir harvest_bbh/images --neg-labels harvest_bbh/labels.csv --dry-run

then run the same command without --dry-run. The dry run needs only pandas, numpy and Pillow.
Training starts from the ImageNet weights (downloaded by fastai); add --init-from best_cleaned_model.pkl
to start from v2's weights instead, for example where that download is blocked.

Training data
  * lab photos: LAB/Diseased and LAB/Healthy (the SAM-cropped v2 set; subfolders are searched too)
  * wild diseased photos with split == train_wild in metadata.csv
  * wild healthy photos you have labelled yourself (for example the iNaturalist brown bullhead
    harvest): NEG_DIR + NEG_LABELS, a CSV with columns filename,label,group (group = observer)
Validation / test
  * wild photos with split == test_wild (diseased and healthy)
  * a held-out share of your labelled healthy photos, split by observer

Why labelled healthy wild photos are required: without them, every healthy photo in training is a lab
photo and every wild photo is diseased, so a model can learn "outdoor angler photo = diseased".

Safeguards
  * every path is made absolute, so relative folder names work
  * a labelled healthy photo whose observer is also a photographer in the wild set goes to the same
    side (train or test) as that photographer's wild photos
  * a labelled healthy photo that is a near-copy of any photo in the wild folder is dropped, so a
    re-posted test photo cannot leak into training
  * lab photos listed in --lab-exclude (copies of wild or iNaturalist photos), and any lab photo within
    --lab-dup-distance of a wild photo, are dropped too: the lab folder holds some internet screenshots

Reports sensitivity, precision and specificity on the wild test set, writes test_predictions_v3.csv
and saves the model to --out.
"""
import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png")


def dhash(path, n=8):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((n + 1, n), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def build_table(a):
    rows, problems = [], []

    # 1. lab photos
    for lab in ("Diseased", "Healthy"):
        d = os.path.abspath(os.path.join(a.lab, lab))
        if not os.path.isdir(d):
            problems.append(f"lab folder not found: {d}")
            continue
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if f.lower().endswith(IMG_EXT):
                    rows.append(dict(path=os.path.join(root, f), label=lab, is_valid=False, source="lab", group="lab"))

    # 2. wild photos: train_wild and test_wild only (held-out, excluded and duplicate photos are never used)
    meta = pd.read_csv(os.path.join(a.wild, "metadata.csv"), dtype=str, keep_default_na=False)
    wild = meta[meta.split.isin(["train_wild", "test_wild"])]
    side = {}
    for _, r in wild.iterrows():
        rows.append(dict(path=os.path.abspath(os.path.join(a.wild, "images", f"{r.img_id}.jpg")),
                         label="Diseased" if r.klass == "diseased" else "Healthy",
                         is_valid=r.split == "test_wild", source="wild", group=r.group))
        side[r.group.strip().lower()] = r.split == "test_wild"

    # 3. labelled healthy photos, split by observer
    neg = pd.read_csv(a.neg_labels, dtype=str, keep_default_na=False)
    for col in ("filename", "label"):
        if col not in neg:
            sys.exit(f"{a.neg_labels} needs a '{col}' column (filename,label,group)")
    neg = neg[neg.label.str.strip().str.lower() == "healthy"].copy()
    if "group" not in neg:
        neg["group"] = ""
    neg["group"] = [g.strip() or f for g, f in zip(neg.group, neg.filename)]
    free = sorted({g for g in neg.group if g.lower() not in side})
    random.Random(a.seed).shuffle(free)
    test_groups = set(free[: int(round(len(free) * a.neg_test_share))])
    for _, r in neg.iterrows():
        g = r.group
        rows.append(dict(path=os.path.abspath(os.path.join(a.neg_dir, r.filename)), label="Healthy",
                         is_valid=side.get(g.lower(), g in test_groups), source="labelled_healthy", group=g))
    shared = sorted({g for g in neg.group if g.lower() in side})
    if shared:
        print(f"{len(shared)} labelled-healthy observers also appear in the wild set; their photos follow that side: {shared}")

    df = pd.DataFrame(rows)

    # 4. every file must exist and open
    hashes, bad = {}, []
    for p in df.path:
        if not os.path.isfile(p):
            bad.append(f"missing: {p}")
            continue
        try:
            hashes[p] = dhash(p)
        except Exception as e:
            bad.append(f"cannot open: {p} ({e})")
    problems += bad

    # 5. drop labelled healthy photos that are near-copies of anything in the wild folder
    wild_h = []
    for f in sorted(os.listdir(os.path.join(a.wild, "images"))):
        if f.lower().endswith(IMG_EXT):
            wild_h.append((f, dhash(os.path.join(a.wild, "images", f))))
    drop = []
    for p in df[df.source == "labelled_healthy"].path:
        if p in hashes:
            for f, h in wild_h:
                if int((hashes[p] != h).sum()) <= a.dup_distance:
                    drop.append((p, f))
                    break
    if drop:
        print(f"dropped {len(drop)} labelled healthy photos that copy a wild photo:")
        for p, f in drop:
            print(f"  {os.path.basename(p)}  ~  {f}")
        df = df[~df.path.isin([p for p, _ in drop])].reset_index(drop=True)

    # 6. lab photos that are copies of wild or iNaturalist photos: the listed ones (--lab-exclude, found by
    #    feature matching) and any near-copy of a wild photo by dHash (--lab-dup-distance; screenshots shift it)
    listed = set()
    if a.lab_exclude:
        listed = set(pd.read_csv(a.lab_exclude, dtype=str, keep_default_na=False).filename)
    ldrop = []
    for p in df[df.source == "lab"].path:
        if os.path.basename(p) in listed:
            ldrop.append((p, "listed in --lab-exclude"))
        elif p in hashes:
            for f, h in wild_h:
                if int((hashes[p] != h).sum()) <= a.lab_dup_distance:
                    ldrop.append((p, f))
                    break
    if ldrop:
        print(f"dropped {len(ldrop)} lab photos that copy a wild or iNaturalist photo")
        for p, f in ldrop:
            if f != "listed in --lab-exclude":
                print(f"  {os.path.basename(p)}  ~  {f}  (not in --lab-exclude)")
        df = df[~df.path.isin([p for p, _ in ldrop])].reset_index(drop=True)
    if listed:
        found = {os.path.basename(p) for p, _ in ldrop}
        missing = sorted(listed - found)
        if missing:
            print(f"note: {len(missing)} names in --lab-exclude were not found among the lab photos")
    return df, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True, help="folder holding Diseased/ and Healthy/ lab photos")
    ap.add_argument("--wild", required=True, help="the bullhead_wild_photos folder")
    ap.add_argument("--neg-dir", required=True, help="folder of your labelled healthy wild photos")
    ap.add_argument("--neg-labels", required=True, help="CSV: filename,label,group")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--neg-test-share", type=float, default=0.3)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dup-distance", type=int, default=5, help="max dHash distance counted as a copy (of 64 bits)")
    ap.add_argument("--lab-exclude", help="CSV with a 'filename' column: lab photos to leave out "
                                          "(copies of wild or iNaturalist photos; see lab_overlap.csv)")
    ap.add_argument("--lab-dup-distance", type=int, default=10,
                    help="max dHash distance at which a lab photo counts as a copy of a wild photo (of 64 bits)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="best_v3_wild.pkl")
    ap.add_argument("--dry-run", action="store_true", help="check the inputs and stop before training")
    ap.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet weights (offline smoke test only)")
    ap.add_argument("--init-from", help="start from this exported fastai model (for example best_cleaned_model.pkl, v2) "
                                        "instead of downloading the ImageNet weights")
    a = ap.parse_args()

    df, problems = build_table(a)
    if a.init_from and not os.path.isfile(a.init_from):
        problems.append(f"--init-from file not found: {a.init_from}")
    print(df.groupby(["source", "label", "is_valid"]).size().rename("photos").to_string())
    tr, va = df[~df.is_valid], df[df.is_valid]
    print(f"train {len(tr)} ({(tr.label == 'Diseased').sum()} diseased) | test {len(va)} ({(va.label == 'Diseased').sum()} diseased)")
    if (tr.source != "lab").any() and not ((tr.source != "lab") & (tr.label == "Healthy")).any():
        problems.append("no healthy wild photos in training: label some first (see the docstring)")
    if problems:
        print("\nPROBLEMS:")
        for p in problems[:50]:
            print("  " + p)
        sys.exit(1)
    if a.dry_run:
        print("\nDry run OK: every photo was found and opens. Run again without --dry-run to train.")
        return

    from fastai.vision.all import (ImageDataLoaders, Normalize, Resize, aug_transforms, error_rate, imagenet_stats,
                                   load_learner, resnet34, set_seed, vision_learner)
    set_seed(a.seed, reproducible=True)
    # squish rather than crop, as v2 did: a crop can cut off a lesion near the edge of a wild photo
    dls = ImageDataLoaders.from_df(df, path="/", fn_col="path", label_col="label", valid_col="is_valid",
                                   item_tfms=Resize(460, method="squish"), batch_tfms=aug_transforms(size=224), bs=32)
    # ImageNet normalisation, added here so it is there however the weights start (fastai adds it only for pretrained=True)
    dls.add_tfms([Normalize.from_stats(*imagenet_stats)], "after_batch")
    learn = vision_learner(dls, resnet34, metrics=error_rate, pretrained=not (a.no_pretrained or a.init_from))
    if a.init_from:
        src = load_learner(a.init_from, cpu=True)
        if [str(v) for v in src.dls.vocab] != [str(v) for v in dls.vocab]:
            sys.exit(f"--init-from classes {list(src.dls.vocab)} differ from {list(dls.vocab)}")
        learn.model.load_state_dict(src.model.state_dict())
        print("starting from the weights of", a.init_from)
    learn.fine_tune(a.epochs)

    probs, _ = learn.get_preds(dl=dls.valid)
    idx = [str(v) for v in dls.vocab].index("Diseased")
    v = df[df.is_valid].reset_index(drop=True)
    v["p_diseased"] = probs[:, idx].numpy()
    v["flagged"] = v.p_diseased >= a.threshold
    for name, d in (("wild test set", v[v.source == "wild"]), ("all test photos", v)):
        tp = int((d.flagged & (d.label == "Diseased")).sum()); fn = int((~d.flagged & (d.label == "Diseased")).sum())
        fp = int((d.flagged & (d.label == "Healthy")).sum()); tn = int((~d.flagged & (d.label == "Healthy")).sum())
        print(f"{name}: TP {tp}  FN {fn}  FP {fp}  TN {tn}  | sensitivity {tp / max(1, tp + fn):.3f}  "
              f"precision {tp / max(1, tp + fp):.3f}  specificity {tn / max(1, tn + fp):.3f}")
    v.to_csv("test_predictions_v3.csv", index=False)
    out = os.path.abspath(a.out)          # absolute: learn.path is "/" here
    learn.export(out)
    print("saved", out)


if __name__ == "__main__":
    main()
