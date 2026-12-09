"""
Check every photo in a folder (and its subfolders) and write a CSV ranked from
most to least likely to show melanoma.

    python3 triage_folder.py PATH/TO/PHOTOS --out triage.csv

Uses the same model, scoring and groups as the web app (see classifier.py).
Set MODEL_PATH to use another model file.
"""

import argparse
import csv
import os
import sys
import time

from classifier import IMAGE_EXTENSIONS, MODEL_PATH, SPECIES_ENABLED, TIERS, check, open_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of photos (subfolders are included)")
    ap.add_argument("--out", default="triage.csv", help="CSV to write (default: triage.csv)")
    a = ap.parse_args()

    paths = sorted(
        os.path.join(dp, f)
        for dp, _, fn in os.walk(a.folder)
        for f in fn
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS and not f.startswith(".")
    )
    if not paths:
        sys.exit(f"No photos found in {a.folder} (looked for {', '.join(sorted(IMAGE_EXTENSIONS))}).")
    print(f"model: {os.path.basename(MODEL_PATH)} | species check: {'on' if SPECIES_ENABLED else 'off'} "
          f"| {len(paths)} photos")

    rows, skipped, t0 = [], [], time.time()
    for k, p in enumerate(paths, 1):
        try:
            r = check(open_image(p))
            r["file"] = os.path.relpath(p, a.folder)
            rows.append(r)
        except Exception as e:
            skipped.append((os.path.relpath(p, a.folder), type(e).__name__))
        if k % 25 == 0 or k == len(paths):
            print(f"  {k}/{len(paths)} done ({time.time() - t0:.0f} s)")

    rows.sort(key=lambda r: r["score"], reverse=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "file", "diseased_score", "tier", "species", "species_confidence", "note"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["file"], f"{r['score']:.3f}", r["tier"], r.get("species", ""),
                        f"{r['species_confidence']:.2f}" if "species_confidence" in r else "",
                        r.get("species_note", "")])

    counts = {k: sum(r["tier"] == k for r in rows) for k in TIERS}
    print(f"wrote {a.out}: {counts['likely']} likely, {counts['possible']} possible, {counts['none']} with no signs")
    if skipped:
        print(f"could not read {len(skipped)}: " + ", ".join(f"{f} ({e})" for f, e in skipped))


if __name__ == "__main__":
    main()
