"""Quick checks of the app, the folder tool and the iNaturalist scanner.

    python3 -m unittest discover -s tests      (from the repository folder)

They need the model files (run `git lfs pull` first) but no network and no
fish photos: they use made-up images and a pretend iNaturalist, so they test
that the tools run and write what they should, not how accurate the models are.
"""
import contextlib
import csv
import io
import os
import runpy
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "app")
sys.path.insert(0, APP)

MODEL = os.path.join(APP, "best_v3_wild.pkl")
MODEL_READY = os.path.exists(MODEL) and os.path.getsize(MODEL) > 1_000_000  # not a Git LFS placeholder


def fake_photo(seed, size=(400, 300)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def jpeg_bytes(seed):
    buf = io.BytesIO()
    fake_photo(seed).save(buf, format="JPEG")
    return buf.getvalue()


@unittest.skipUnless(MODEL_READY, "model file missing: run `git lfs pull`")
class TestTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import classifier
        cls.classifier = classifier
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_check_one_photo(self):
        r = self.classifier.check(fake_photo(1))
        self.assertTrue(0 <= r["score"] <= 1)
        self.assertIn(r["tier"], self.classifier.TIERS)
        if self.classifier.SPECIES_ENABLED:
            self.assertIn(r["species"], list(self.classifier.SPECIES_NAMES) + ["bullhead_unclear", "unclear"])
            self.assertTrue(0 <= r["species_confidence"] <= 1)
            self.assertTrue(r["species_label"])

    def test_species_wording(self):
        call = self.classifier.call_species
        p = lambda **kw: sorted(kw.items(), key=lambda kv: kv[1], reverse=True)
        clear = call(p(brown_bullhead=.9, black_bullhead=.04, yellow_bullhead=.03, channel_catfish=.01,
                       burbot=.01, brindled_madtom=.01))
        self.assertEqual((clear["species"], clear["note"]), ("brown_bullhead", ""))
        other = call(p(burbot=.93, brown_bullhead=.04, black_bullhead=.01, yellow_bullhead=.01,
                       channel_catfish=.005, brindled_madtom=.005))
        self.assertEqual(other["species"], "burbot")
        self.assertIn("only been tested on bullheads", other["note"])
        fairly_sure = call(p(channel_catfish=.8, brown_bullhead=.1, black_bullhead=.05, yellow_bullhead=.03,
                             burbot=.01, brindled_madtom=.01))
        self.assertEqual(fairly_sure["species"], "unclear")  # other species are named only from 0.9
        self.assertTrue(fairly_sure["label"].startswith("Species unclear: channel catfish (80%)"))
        self.assertIn("bullhead or a channel catfish", fairly_sure["note"])  # unclear answers get a caution too
        mixed = call(p(black_bullhead=.45, brown_bullhead=.3, yellow_bullhead=.15, channel_catfish=.05,
                       burbot=.03, brindled_madtom=.02))
        self.assertEqual(mixed["species"], "bullhead_unclear")
        self.assertAlmostEqual(mixed["confidence"], .9)
        self.assertTrue(mixed["label"].startswith("Bullhead, species unclear (black 45%"))
        unsure = call(p(channel_catfish=.4, brown_bullhead=.3, burbot=.15, black_bullhead=.1,
                        yellow_bullhead=.03, brindled_madtom=.02))
        self.assertEqual(unsure["species"], "unclear")
        self.assertTrue(unsure["label"].startswith("Species unclear: bullhead (43%) or channel catfish (40%)"))
        self.assertIn("If it is a channel catfish", unsure["note"])
        self.assertEqual(mixed["note"], "")  # likely a bullhead: no caution

    def test_web_app(self):
        import app as webapp
        c = webapp.app.test_client()
        self.assertEqual(c.get("/").status_code, 200)
        r = c.post("/", data={"mode": "single", "photo": (io.BytesIO(jpeg_bytes(2)), "a.jpg")},
                   content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Score", r.data)
        files = [(io.BytesIO(jpeg_bytes(3)), "b.jpg"), (io.BytesIO(jpeg_bytes(4)), "c.jpg"),
                 (io.BytesIO(b"not a photo"), "notes.txt")]
        r = c.post("/", data={"mode": "batch", "photos": files}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"notes.txt", r.data)  # listed as skipped, not a crash

    def test_folder_tool(self):
        d = os.path.join(self.tmp, "photos")
        os.makedirs(os.path.join(d, "sub"))
        fake_photo(5).save(os.path.join(d, "one.jpg"))
        fake_photo(6).save(os.path.join(d, "sub", "two.png"))
        out = os.path.join(self.tmp, "triage.csv")
        sys.argv = ["triage_folder.py", d, "--out", out]
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(os.path.join(APP, "triage_folder.py"), run_name="__main__")
        rows = list(csv.DictReader(open(out)))
        self.assertEqual(sorted(r["file"] for r in rows), ["one.jpg", os.path.join("sub", "two.png")])
        self.assertEqual([r["rank"] for r in rows], ["1", "2"])
        scores = [float(r["diseased_score"]) for r in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_inaturalist_scan(self):
        import scan_inaturalist as scan

        def fake_api(path, params, pause=0):
            if path == "taxa":
                return {"results": [{"id": 1, "name": params["q"], "rank": "species"}]}
            if path == "places/autocomplete":
                return {"results": [{"id": 7, "display_name": "Somewhere"}]}
            if params.get("id_below"):
                return {"results": []}
            return {"results": [
                {"id": 100 + k, "observed_on": "2026-07-01", "place_guess": "A lake", "quality_grade": "research",
                 "user": {"login": f"u{k}"}, "taxon": {"name": "Ameiurus nebulosus"},
                 "photos": [{"id": 10 + k, "url": f"x://{k}/square.jpg", "license_code": "cc-by-nc",
                             "attribution": f"(c) u{k}, some rights reserved (CC BY-NC)"},
                            {"id": 20 + k, "url": f"x://{k + 2}/square.jpg", "license_code": None,
                             "attribution": "(c) u, all rights reserved"}]} for k in range(2)]}

        scan.api_get = fake_api
        scan.fetch_bytes = lambda url, pause=0: jpeg_bytes(int(url.split("//")[1].split("/")[0]))
        out = os.path.join(self.tmp, "scan")
        sys.argv = ["scan_inaturalist.py", "--place", "Somewhere", "--since", "2026-06-01", "--out", out]
        with contextlib.redirect_stdout(io.StringIO()):
            scan.main()
        rows = list(csv.DictReader(open(os.path.join(out, "scan.csv"))))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["licence"] == "cc-by-nc" for r in rows))
        self.assertEqual(sorted(os.listdir(os.path.join(out, "photos"))), ["100_10.jpg", "101_11.jpg"])
        self.assertTrue(os.path.exists(os.path.join(out, "review.html")))


if __name__ == "__main__":
    unittest.main()
