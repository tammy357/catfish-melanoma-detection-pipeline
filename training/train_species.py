"""Train the species check: which of six species a photo most likely shows.

    python train_species.py --photos species_photos --init-from ../app/best_v3_wild.pkl --dry-run
    python train_species.py --photos species_photos --init-from ../app/best_v3_wild.pkl \
        --train-only-obs bullhead_wild_photos/inat/labels.csv --out best_species.pkl

--photos is the folder made by fetch_species_photos.py (metadata.csv plus one
subfolder per species). Observers are split between training and test, so no
photographer's photos appear on both sides.

--train-only-obs: a CSV with an obs_id column. Every observer with one of
these observations goes to the training side. Use it for the iNaturalist
photos the melanoma model was trained or tested on, so the test photos are
new to the model the species check starts from.

--exclude-obs: a CSV with an obs_id column. These observations are left out
altogether, for example iNaturalist observations that are also in a separate
set of photos the species check will be tested on.

--extra-train: a CSV with path and species columns, for photos that go on the
training side only. iNaturalist photos are nearly all of healthy fish, and a
model trained on them alone reads melanoma's dark blotches as the markings of
spotted species (burbot, channel catfish, madtoms). Adding photos of diseased
bullheads whose species is known teaches it otherwise.

The resnet34 body starts from --init-from (a fastai model with the same
architecture, here the melanoma model v3) when ImageNet weights are not
available; leave it out to start from ImageNet's weights instead (needs a
download).

Photos are padded to a square rather than cropped, so the tail, fins and chin
barbels (the features that tell these species apart) stay in view.

Prints overall and per-species accuracy on the held-out observers and the
confusion matrix (one view per photo), and writes next to --out:
<name>_split.csv (every photo and its side) and <name>_test_predictions.csv.
"""
import argparse
import os
import random
import time

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--init-from", help="fastai resnet34 model whose body weights to start from")
    ap.add_argument("--train-only-obs", help="CSV with an obs_id column; their observers stay on the training side")
    ap.add_argument("--exclude-obs", help="CSV with an obs_id column; these observations are left out entirely "
                                          "(for example ones in a separate test set)")
    ap.add_argument("--extra-train", help="CSV with path and species columns: more photos for the training side "
                                          "only, such as photos of diseased fish")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--test-share", type=float, default=0.2, help="share of observers held out for testing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="best_species.pkl")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    meta = pd.read_csv(os.path.join(a.photos, "metadata.csv"), dtype=str, keep_default_na=False)
    meta["path"] = [os.path.abspath(os.path.join(a.photos, f)) for f in meta.file]
    meta = meta[[os.path.exists(p) for p in meta.path]].drop_duplicates("path").reset_index(drop=True)

    from PIL import Image
    bad = []
    for p in meta.path:
        try:
            with Image.open(p) as im:
                im.load()
        except Exception as e:
            bad.append((p, type(e).__name__))
    if bad:
        print(f"dropping {len(bad)} photos that do not open:", bad[:5])
        meta = meta[~meta.path.isin([p for p, _ in bad])].reset_index(drop=True)

    if a.exclude_obs:
        drop = set(pd.read_csv(a.exclude_obs, dtype=str, keep_default_na=False).obs_id)
        n = int(meta.obs_id.isin(drop).sum())
        meta = meta[~meta.obs_id.isin(drop)].reset_index(drop=True)
        print(f"left out {n} photos whose observations are listed in {a.exclude_obs}")
    forced = set()
    if a.train_only_obs:
        seen = set(pd.read_csv(a.train_only_obs, dtype=str, keep_default_na=False).obs_id)
        forced = set(meta.loc[meta.obs_id.isin(seen), "observer"])
        print(f"{int(meta.obs_id.isin(seen).sum())} photos come from observations in {a.train_only_obs}; "
              f"their {len(forced)} observers stay on the training side")
    observers = sorted(set(meta.observer))
    rng = random.Random(a.seed)
    test_obs = {o for o in observers if rng.random() < a.test_share and o not in forced}
    meta["is_valid"] = meta.observer.isin(test_obs)
    print(pd.crosstab(meta.species, meta.is_valid.map({False: "train", True: "test"})))
    print(f"observers: {len(observers)} ({len(test_obs)} held out)")
    if a.extra_train:
        ext = pd.read_csv(a.extra_train, dtype=str, keep_default_na=False)
        unknown = set(ext.species) - set(meta.species)
        if unknown:
            raise SystemExit(f"--extra-train has species the photos folder does not: {sorted(unknown)}")
        ext["path"] = [os.path.abspath(p) for p in ext.path]
        ok = []
        for p in ext.path:
            try:
                with Image.open(p) as im:
                    im.load()
                ok.append(True)
            except Exception:
                ok.append(False)
        ext = ext[ok]
        meta = pd.concat([meta, pd.DataFrame({"path": ext.path, "file": ext.path, "species": ext.species,
                                              "observer": "extra", "is_valid": False})], ignore_index=True)
        print(f"added {len(ext)} training-only photos from {a.extra_train}:",
              ext.species.value_counts().to_dict())
    if a.dry_run:
        print("Dry run OK. Run again without --dry-run to train.")
        return

    from pathlib import Path
    from fastai.callback.tracker import SaveModelCallback
    from fastai.vision.all import (ImageDataLoaders, Normalize, PadMode, Resize, ResizeMethod, accuracy,
                                   aug_transforms, imagenet_stats, load_learner, resnet34, set_seed,
                                   vision_learner)
    t0 = time.time()
    out = os.path.abspath(a.out)
    ck = Path(os.path.dirname(out)) / (os.path.splitext(os.path.basename(out))[0] + "_checkpoints")
    # When carrying on after a stop, seed differently, so the batches and augmentations of the epochs
    # already trained are not replayed (with the same seed the model would see them again and overfit)
    n_saved = int((ck / "frozen.pth").exists()) + len(list(ck.glob("epoch_*.pth")))
    set_seed(a.seed + 1000 * n_saved)
    dls = ImageDataLoaders.from_df(meta, path="/", fn_col="path", label_col="species", valid_col="is_valid",
                                   item_tfms=Resize(460, method=ResizeMethod.Pad, pad_mode=PadMode.Zeros),
                                   batch_tfms=[*aug_transforms(size=224), Normalize.from_stats(*imagenet_stats)],
                                   bs=32, seed=a.seed)
    learn = vision_learner(dls, resnet34, metrics=accuracy, pretrained=not a.init_from)
    if a.init_from:
        init = load_learner(a.init_from)
        learn.model[0].load_state_dict(init.model[0].state_dict())
        print(f"starting from the body weights of {a.init_from}")

    # fastai's fine_tune (one epoch with the body frozen, then all layers), written out so that it saves
    # after every epoch: if the run stops, the same command carries on from the last finished epoch.
    learn.path, learn.model_dir = ck.parent, ck.name
    base_lr = 2e-3
    # the checkpoints are this script's own files; their optimizer state holds numpy numbers, which
    # fastai's default "weights only" loading refuses
    if (ck / "frozen.pth").exists():
        learn.load("frozen", weights_only=False)
        print("loaded the checkpoint after the frozen epoch")
    else:
        learn.freeze()
        learn.fit_one_cycle(1, slice(base_lr), pct_start=0.99)
        learn.save("frozen")
    learn.unfreeze()
    done = sorted(int(p.stem.split("_")[1]) for p in ck.glob("epoch_*.pth"))
    start = done[-1] + 1 if done else 0
    if start:
        learn.load(f"epoch_{start - 1}", weights_only=False)
        print(f"carrying on after epoch {start} of {a.epochs}")
    if start < a.epochs:
        learn.fit_one_cycle(a.epochs, slice(base_lr / 2 / 100, base_lr / 2), pct_start=0.3, div=5.0,
                            start_epoch=start, cbs=[SaveModelCallback(every_epoch=True, fname="epoch", with_opt=True)])

    probs, targs = learn.get_preds(dl=dls.valid)
    vocab = list(dls.vocab)
    pred = probs.argmax(1).numpy()
    targ = targs.numpy()
    print(f"\nheld-out accuracy (one view per photo): {(pred == targ).mean():.3f} on {len(targ)} photos")
    print(pd.crosstab(pd.Series([vocab[t] for t in targ], name="true"),
                      pd.Series([vocab[p] for p in pred], name="predicted")))
    for k, s in enumerate(vocab):
        m = targ == k
        if m.any():
            print(f"  {s}: {(pred[m] == k).mean():.2f} of {int(m.sum())}")
    learn.path, learn.model_dir = Path("/"), "models"  # so the exported model does not point at the checkpoints
    learn.export(out)
    stem = os.path.splitext(out)[0]
    meta.drop(columns=["path"]).assign(side=meta.is_valid.map({False: "train", True: "test"})) \
        .drop(columns=["is_valid"]).to_csv(stem + "_split.csv", index=False)
    test = meta[meta.is_valid].reset_index(drop=True)
    for k, s in enumerate(vocab):
        test[f"p_{s}"] = probs[:, k].numpy()
    test["predicted"] = [vocab[p] for p in pred]
    test.drop(columns=["path", "is_valid"]).to_csv(stem + "_test_predictions.csv", index=False)
    print(f"saved {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
