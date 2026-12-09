"""Download openly licensed iNaturalist photos of each species, for the species check.

For each species: research-grade observations with a photo under CC0, CC BY or
CC BY-NC, the first such photo of each observation, at
most --per-observer observations from one person (so no single photographer
dominates), up to --per-species observations, spread across all years.

    python fetch_species_photos.py --out species_photos

Writes species_photos/<species>/<obs_id>_<photo_id>.jpg and
species_photos/metadata.csv (species, observer, date, place, licence,
attribution, observation link). Keep the attribution with the photos: CC BY
photos must be credited, and CC BY-NC photos may not be used commercially.

Uses the public iNaturalist API (no key needed) and waits between requests,
as iNaturalist asks (about one API request a second).
"""
import argparse
import csv
import http.client
import json
import os
import random
import time
import urllib.parse
import urllib.request

API = "https://api.inaturalist.org/v1"
SPECIES = {
    "brown_bullhead": "Ameiurus nebulosus",
    "black_bullhead": "Ameiurus melas",
    "yellow_bullhead": "Ameiurus natalis",
    "channel_catfish": "Ictalurus punctatus",
    "burbot": "Lota lota",
    "brindled_madtom": "Noturus miurus",
}
# The same three licences as the iNaturalist photos v3 was trained on. No-derivatives (ND) and
# share-alike (SA) photos are left out: whether a trained model counts as a derivative is unsettled.
OPEN_LICENCES = "cc0,cc-by,cc-by-nc"
UA = {"User-Agent": "bullhead-melanoma-species-check (non-commercial research)"}


def fetch(url, pause, tries=4):
    """GET with a pause first, and a few retries when a transfer breaks off."""
    for k in range(tries):
        time.sleep(pause * (3 ** k))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, IncompleteRead
            if k == tries - 1 or getattr(e, "code", 0) in (403, 404):
                raise


def get_json(url, pause=1.1):
    return json.loads(fetch(url, pause))


def taxon_id(name):
    q = urllib.parse.urlencode({"q": name, "rank": "species", "per_page": 10})
    for t in get_json(f"{API}/taxa?{q}")["results"]:
        if t["name"].lower() == name.lower():
            return t["id"], t.get("preferred_common_name", "")
    raise SystemExit(f"no exact iNaturalist taxon for {name}")


def count(tid):
    q = urllib.parse.urlencode({"taxon_id": tid, "quality_grade": "research", "photos": "true",
                                "photo_license": OPEN_LICENCES, "per_page": 0})
    return get_json(f"{API}/observations?{q}")["total_results"]


def observations(tid, max_obs):
    """Research-grade observations with open-licence photos, oldest first, by id."""
    out, last = [], 0
    while len(out) < max_obs:
        q = urllib.parse.urlencode({"taxon_id": tid, "quality_grade": "research", "photos": "true",
                                    "photo_license": OPEN_LICENCES, "per_page": 100, "order_by": "id",
                                    "order": "asc", "id_above": last})
        res = get_json(f"{API}/observations?{q}")["results"]
        if not res:
            break
        last = res[-1]["id"]
        # keep only what is used, so tens of thousands of observations fit in memory
        out += [{"id": o["id"], "user": {"login": (o.get("user") or {}).get("login", "")},
                 "observed_on": o.get("observed_on"), "place_guess": o.get("place_guess"),
                 "photos": [{k: p.get(k) for k in ("id", "url", "license_code", "attribution")}
                            for p in o.get("photos", [])]} for o in res]
    return out


def first_open_photo(o):
    for p in o.get("photos", []):
        if p.get("license_code") in OPEN_LICENCES.split(","):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="species_photos")
    ap.add_argument("--per-species", type=int, default=500)
    ap.add_argument("--per-observer", type=int, default=5)
    ap.add_argument("--scan", type=int, default=30000,
                    help="observations to look through per species (all of them for these six)")
    ap.add_argument("--size", default="medium", choices=["medium", "large"],
                    help="medium: 500 px on the long side, plenty for a 224 px model; large: 1024 px")
    ap.add_argument("--species", nargs="*", default=list(SPECIES), help=f"any of {', '.join(SPECIES)}")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "metadata.csv")
    have = set()
    if os.path.exists(meta_path):  # resume
        with open(meta_path) as fh:
            have = {r["file"] for r in csv.DictReader(fh)}
    new_file = not os.path.exists(meta_path)
    fh = open(meta_path, "a", newline="")
    w = csv.writer(fh)
    if new_file:
        w.writerow(["species", "taxon_id", "obs_id", "photo_id", "file", "observer", "observed_on", "place",
                    "licence", "attribution", "obs_url"])
    rng = random.Random(a.seed)
    for slug in a.species:
        tid, common = taxon_id(SPECIES[slug])
        print(f"{slug}: {count(tid)} research-grade observations with an open-licence photo", flush=True)
        obs = observations(tid, a.scan)
        rng.shuffle(obs)
        per_obs, chosen = {}, []
        for o in obs:
            login = (o.get("user") or {}).get("login", "")
            p = first_open_photo(o)
            if not p or per_obs.get(login, 0) >= a.per_observer:
                continue
            per_obs[login] = per_obs.get(login, 0) + 1
            chosen.append((o, p, login))
            if len(chosen) >= a.per_species:
                break
        print(f"{slug} ({SPECIES[slug]}, taxon {tid}): {len(obs)} observations scanned, {len(chosen)} chosen "
              f"from {len(set(c[2] for c in chosen))} observers", flush=True)
        os.makedirs(os.path.join(a.out, slug), exist_ok=True)
        for k, (o, p, login) in enumerate(chosen, 1):
            rel = f"{slug}/{o['id']}_{p['id']}.jpg"
            if rel in have:
                continue
            url = p["url"].replace("square", a.size)
            try:
                data = fetch(url, 0.25)
            except Exception as e:
                print(f"  skip {rel}: {type(e).__name__}", flush=True)
                continue
            with open(os.path.join(a.out, rel), "wb") as img:
                img.write(data)
            w.writerow([slug, tid, o["id"], p["id"], rel, login, o.get("observed_on") or "",
                        o.get("place_guess") or "", p.get("license_code", ""), p.get("attribution", ""),
                        f"https://www.inaturalist.org/observations/{o['id']}"])
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(chosen)}", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
