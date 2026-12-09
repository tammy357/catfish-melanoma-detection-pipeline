"""Scan recent iNaturalist observations for possible melanoma.

    python3 scan_inaturalist.py --place "Nova Scotia" --since 2026-06-01 --out scan_ns

Finds observations with photos of bullheads (genus Ameiurus), channel catfish
and burbot (change with --taxa) in a place and date range, downloads up to
--photos-per-obs photos of each, checks every photo with the melanoma model
(and the species check, if installed), and writes:

    scan_ns/scan.csv      one row per observation, most likely first
    scan_ns/review.html   the likely and possible ones, with thumbnails and links
    scan_ns/photos/       the downloaded photos

Only openly licensed photos (CC0 and Creative Commons) are downloaded unless
--all-licences is given. Keep each photo's credit and licence if you reuse it.
Uses the public iNaturalist API (no account needed) at about one request a
second, as iNaturalist asks.
"""
import argparse
import csv
import html
import http.client
import io
import json
import os
import time
import urllib.parse
import urllib.request

API = "https://api.inaturalist.org/v1"
UA = {"User-Agent": "bullhead-melanoma-scan (non-commercial research)"}
OPEN_LICENCES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nd,cc-by-nc-sa,cc-by-nc-nd"


def fetch_bytes(url, pause=0.25, tries=4):
    """GET with a pause first, and a few retries when a transfer breaks off."""
    for k in range(tries):
        time.sleep(pause * (3 ** k))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, IncompleteRead
            if k == tries - 1 or getattr(e, "code", 0) in (403, 404):
                raise


def api_get(path, params, pause=1.1):
    return json.loads(fetch_bytes(f"{API}/{path}?{urllib.parse.urlencode(params)}", pause))


def taxon_ids(names):
    ids = []
    for name in names:
        res = api_get("taxa", {"q": name, "per_page": 10})["results"]
        match = [t for t in res if t["name"].lower() == name.lower()]
        if not match:
            raise SystemExit(f"no iNaturalist taxon named {name!r}")
        ids.append(match[0]["id"])
        print(f"taxon: {match[0]['name']} ({match[0].get('rank', '')}) id {match[0]['id']}")
    return ids


def place_id(name):
    res = api_get("places/autocomplete", {"q": name, "per_page": 5})["results"]
    if not res:
        raise SystemExit(f"no iNaturalist place matching {name!r}; try --place-id")
    print(f"place: {res[0]['display_name']} (id {res[0]['id']})")
    return res[0]["id"]


def observations(params, max_obs):
    out, below = [], None
    while len(out) < max_obs:
        q = dict(params, per_page=100, order_by="id", order="desc")
        if below:
            q["id_below"] = below
        res = api_get("observations", q)["results"]
        if not res:
            break
        out += res
        below = res[-1]["id"]
    return out[:max_obs]


def photo_licence(p):
    return p.get("license_code") or "all rights reserved"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--place", help="place name, e.g. 'Nova Scotia' or 'Minnesota'")
    ap.add_argument("--place-id", type=int, help="iNaturalist place id (instead of --place)")
    ap.add_argument("--since", required=True, help="first date, YYYY-MM-DD")
    ap.add_argument("--until", help="last date, YYYY-MM-DD (default: today)")
    ap.add_argument("--taxa", default="Ameiurus,Ictalurus punctatus,Lota lota",
                    help="comma-separated scientific names (default: bullheads, channel catfish, burbot)")
    ap.add_argument("--quality", default="research,needs_id", help="iNaturalist quality grades to include")
    ap.add_argument("--max-obs", type=int, default=200, help="most observations to check (newest first)")
    ap.add_argument("--photos-per-obs", type=int, default=3)
    ap.add_argument("--all-licences", action="store_true",
                    help="also download 'all rights reserved' photos (for screening only; do not reuse them)")
    ap.add_argument("--out", default="inat_scan")
    a = ap.parse_args()
    if not (a.place or a.place_id):
        ap.error("give --place or --place-id")

    import classifier  # loads the models (after the arguments are checked)

    params = {"taxon_id": ",".join(map(str, taxon_ids([t.strip() for t in a.taxa.split(",") if t.strip()]))),
              "place_id": a.place_id or place_id(a.place), "d1": a.since, "photos": "true",
              "quality_grade": a.quality}
    if a.until:
        params["d2"] = a.until
    if not a.all_licences:
        params["photo_license"] = OPEN_LICENCES
    obs = observations(params, a.max_obs)
    print(f"{len(obs)} observations to check")

    os.makedirs(os.path.join(a.out, "photos"), exist_ok=True)
    rows, t0 = [], time.time()
    for k, o in enumerate(obs, 1):
        photos = [p for p in o.get("photos", []) if a.all_licences or p.get("license_code")][: a.photos_per_obs]
        best = None
        for p in photos:
            name = f"{o['id']}_{p['id']}.jpg"
            path = os.path.join(a.out, "photos", name)
            try:
                if not os.path.exists(path):
                    data = fetch_bytes(p["url"].replace("square", "large"))
                    with open(path, "wb") as fh:
                        fh.write(data)
                r = classifier.check(classifier.open_image(path))
            except Exception as e:
                print(f"  skipped photo {name}: {type(e).__name__}")
                continue
            r.update(photo=name, licence=photo_licence(p), credit=p.get("attribution", ""))
            if best is None or r["score"] > best["score"]:
                best = r
        if best is None:
            continue
        taxon = o.get("taxon") or {}
        rows.append({
            "obs_url": f"https://www.inaturalist.org/observations/{o['id']}",
            "observed_on": o.get("observed_on") or "",
            "place": o.get("place_guess") or "",
            "observer": (o.get("user") or {}).get("login", ""),
            "inat_identification": f"{taxon.get('preferred_common_name') or ''} ({taxon.get('name', '')})".strip(),
            "quality": o.get("quality_grade", ""),
            "photos_checked": len(photos),
            **best,
        })
        if k % 25 == 0 or k == len(obs):
            print(f"  {k}/{len(obs)} observations ({time.time() - t0:.0f} s)")

    rows.sort(key=lambda r: r["score"], reverse=True)
    cols = ["rank", "diseased_score", "tier", "species", "species_confidence", "obs_url", "observed_on", "place",
            "observer", "inat_identification", "quality", "photos_checked", "photo", "licence", "credit", "note"]
    with open(os.path.join(a.out, "scan.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(rows, 1):
            w.writerow([i, f"{r['score']:.3f}", r["tier"], r.get("species", ""),
                        f"{r['species_confidence']:.2f}" if "species_confidence" in r else "", r["obs_url"],
                        r["observed_on"], r["place"], r["observer"], r["inat_identification"], r["quality"],
                        r["photos_checked"], r["photo"], r["licence"], r["credit"], r.get("species_note", "")])

    flagged = [r for r in rows if r["tier"] in ("likely", "possible")]
    cards = "\n".join(
        f"<div class='c'><a href='{html.escape(r['obs_url'])}'><img src='photos/{html.escape(r['photo'])}'></a>"
        f"<div><b class='{r['tier']}'>{html.escape(classifier.TIERS[r['tier']])}</b> "
        f"(score {r['score']:.2f})<br>{html.escape(r.get('species_label', ''))}<br>"
        f"{html.escape(r['inat_identification'])}, {html.escape(r['observed_on'])}<br>{html.escape(r['place'])}<br>"
        f"<a href='{html.escape(r['obs_url'])}'>open on iNaturalist</a><br>"
        f"<small>{html.escape(r['credit'] or r['licence'])}</small></div></div>"
        for r in flagged)
    page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>iNaturalist scan</title>
<style>body{{font-family:-apple-system,Arial,sans-serif;max-width:900px;margin:30px auto;padding:0 16px}}
.c{{display:flex;gap:14px;border-bottom:1px solid #eee;padding:12px 0}} .c img{{width:260px;border-radius:6px}}
.likely{{color:#b91c1c}} .possible{{color:#b45309}}</style>
<h1>iNaturalist scan</h1><p>{len(rows)} observations checked; {sum(r['tier'] == 'likely' for r in rows)} likely and
{sum(r['tier'] == 'possible' for r in rows)} possible, shown below, most likely first. This is a screening aid:
please check each one yourself. Photo credits are under each photo.</p>
{cards or '<p>No observations were flagged.</p>'}</html>"""
    with open(os.path.join(a.out, "review.html"), "w") as fh:
        fh.write(page)
    print(f"wrote {a.out}/scan.csv and {a.out}/review.html: {len(flagged)} of {len(rows)} observations flagged")


if __name__ == "__main__":
    main()
