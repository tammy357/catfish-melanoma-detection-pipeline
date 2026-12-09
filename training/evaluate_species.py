"""Test the species check the way the app uses it (four views per photo, averaged).

    python evaluate_species.py --model best_species.pkl --photos species_photos \
        --split best_species_split.csv --out species_eval

--split is the <name>_split.csv written by train_species.py; its "test" rows
(observers the model never saw) are scored. Optionally --extra takes a CSV of
outside photos with columns path and stated (the species someone gave for the
photo, or "unknown"), for example photos sent in by the public, and reports
what the species check calls them.

Reports the most likely species (accuracy per species and confusion matrix),
the broader group (bullhead, channel catfish, burbot, madtom), how accuracy and
coverage change with the "species unclear" cut-off, and what the app shows:
a named species, "bullhead, species unclear" or "species unclear" (see
call_species in app/classifier.py). Writes <out>/test_predictions.csv and,
with --extra, <out>/extra_predictions.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = {"brown_bullhead": "bullhead", "black_bullhead": "bullhead", "yellow_bullhead": "bullhead",
         "channel_catfish": "channel catfish", "burbot": "burbot", "brindled_madtom": "madtom"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--photos", required=True, help="folder that the split's file column is relative to")
    ap.add_argument("--split", required=True)
    ap.add_argument("--extra", help="CSV with path and stated columns: outside photos to check")
    ap.add_argument("--out", default="species_eval")
    a = ap.parse_args()
    os.environ["SPECIES_MODEL_PATH"] = os.path.abspath(a.model)
    sys.path.insert(0, os.path.join(HERE, "..", "app"))
    import classifier  # the app's own views, species model and wording

    os.makedirs(a.out, exist_ok=True)
    vocab = list(classifier.species_learn.dls.vocab)

    def score(df, paths):
        rows = []
        for k, p in enumerate(paths, 1):
            probs = classifier.species_probs(classifier.open_image(p))
            call = classifier.call_species(probs)
            d = dict(probs)
            rows.append([d[s] for s in vocab] + [call["species"], call["confidence"], call["label"], call["note"]])
            if k % 100 == 0:
                print(f"  {k}/{len(paths)}", flush=True)
        r = pd.DataFrame(rows, columns=[f"p_{s}" for s in vocab] + ["app_species", "app_confidence", "app_label", "app_note"])
        df = pd.concat([df.reset_index(drop=True), r], axis=1)
        P = df[[f"p_{s}" for s in vocab]].to_numpy()
        df["predicted"] = [vocab[i] for i in P.argmax(1)]
        df["confidence"] = P.max(1)
        # the broad group as the app judges it: each group's probabilities summed
        groups = sorted(set(GROUP.values()))
        GP = np.stack([P[:, [vocab.index(s) for s in vocab if GROUP[s] == g]].sum(1) for g in groups], 1)
        df["predicted_group"] = [groups[i] for i in GP.argmax(1)]
        df["group_confidence"] = GP.max(1)
        return df

    def app_outcome(true, app):
        if app == "unclear":
            return "species unclear"
        if app == "bullhead_unclear":
            return "bullhead, species unclear" + ("" if GROUP.get(true) == "bullhead" else " (wrong group)")
        return "named, right" if app == true else "named, wrong"

    split = pd.read_csv(a.split, dtype=str, keep_default_na=False)
    test = score(split[split.side == "test"], [os.path.join(a.photos, f) for f in split[split.side == "test"].file])
    test["app_outcome"] = [app_outcome(t, s) for t, s in zip(test.species, test.app_species)]
    test.to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)

    ok = test.predicted == test.species
    print(f"\nheld-out photos: {len(test)} from {test.observer.nunique()} observers")
    print(f"most likely species right: {int(ok.sum())} of {len(test)} ({ok.mean():.3f})")
    print(pd.crosstab(test.species.rename("true"), test.predicted.rename("predicted")))
    for s in vocab:
        m = test.species == s
        print(f"  {s}: {int(ok[m].sum())} of {int(m.sum())} ({ok[m].mean():.2f})")
    g_ok = test.species.map(GROUP) == test.predicted_group
    print(f"\ngroup (bullhead, channel catfish, burbot, madtom) right: {int(g_ok.sum())} of {len(test)} ({g_ok.mean():.3f})")
    print(pd.crosstab(test.species.map(GROUP).rename("true group"), test.predicted_group.rename("predicted group")))

    print("\n'species unclear' cut-off: share of photos named, and accuracy among them")
    for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
        named = test.confidence >= t
        print(f"  {t:.1f}: named {named.mean():.2f} ({int(named.sum())}) | accuracy {ok[named].mean():.3f}")

    print(f"\nwhat the app shows (cut-off {classifier.SPECIES_MIN_CONFIDENCE}), by true species:")
    print(pd.crosstab(test.species.rename("true"), test.app_outcome.rename("app shows"), margins=True))
    bh = test[test.species.map(GROUP) == "bullhead"]
    print(f"bullheads shown with a note that they look like another species: {int((bh.app_note != '').sum())} of {len(bh)}")

    if a.extra:
        ex = pd.read_csv(a.extra, dtype=str, keep_default_na=False)
        ex = score(ex, list(ex.path))
        ex.to_csv(os.path.join(a.out, "extra_predictions.csv"), index=False)
        print(f"\noutside photos: {len(ex)}")
        print(pd.crosstab(ex.stated.rename("stated"), ex.predicted_group.rename("group")))
        print()
        print(pd.crosstab(ex.stated.rename("stated"), ex.predicted.rename("most likely")))
        print()
        print(pd.crosstab(ex.stated.rename("stated"), ex.app_species.rename("app shows")))
        print("\nshown with a note that the fish looks like another species:")
        print(pd.crosstab(ex.stated.rename("stated"), (ex.app_note != "").rename("note")))


if __name__ == "__main__":
    main()
