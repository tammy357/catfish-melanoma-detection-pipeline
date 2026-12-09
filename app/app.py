"""
Brown Bullhead Catfish Melanoma Detector -- Flask app, v3
---------------------------------------------------------
A screening aid: it ranks photos so that a person looks at the likeliest
cases first. It does not diagnose.

  * One photo: a triage tier, the model's score, the species check (when its
    model file is present) and a Grad-CAM heatmap showing where the model looked.
  * Many photos at once ("Check a batch"): every photo scored, sorted from
    most to least likely, with species and a CSV to download.

Scoring, tiers and the model file live in classifier.py, shared with
triage_folder.py (the same check for a whole folder, from the command line).
"""

import base64
import csv
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, render_template, request
from PIL import Image

import classifier
from classifier import TIERS, learn, open_image

app = Flask(__name__)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[0, class_idx].backward()

        activations = self.activations[0]
        gradients = self.gradients[0].to(activations.device)
        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


target_layer = learn.model[0][-1][-1]
gradcam = GradCAM(learn.model, target_layer)


def heatmap_png(img: Image.Image) -> str:
    """Grad-CAM for the 'Diseased' class on the photo as uploaded."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    learn.model.to(device)
    dl = learn.dls.test_dl([np.array(img)])
    x, = dl.one_batch()
    cam = gradcam.generate(x.to(device), classifier.DISEASED_IDX)
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    ax.imshow(cam_resized, cmap="jet", alpha=0.45)
    ax.axis("off")
    fig.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def check_one(file_storage):
    img = open_image(file_storage.stream)
    r = classifier.check(img)
    r.update(label=TIERS[r["tier"]], overlay=heatmap_png(img))
    return r


def check_batch(files):
    rows, skipped = [], []
    for f in files:
        if not f or not f.filename:
            continue
        try:
            r = classifier.check(open_image(f.stream))
            r["file"] = f.filename
            rows.append(r)
        except Exception as e:  # unreadable or unsupported file: list it, keep going
            skipped.append(f"{f.filename} ({type(e).__name__})")
    rows.sort(key=lambda r: r["score"], reverse=True)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["rank", "file", "diseased_score", "tier", "species", "species_confidence", "note"])
    for i, r in enumerate(rows, 1):
        w.writerow([i, r["file"], f"{r['score']:.3f}", r["tier"], r.get("species", ""),
                    f"{r['species_confidence']:.2f}" if "species_confidence" in r else "", r.get("species_note", "")])
    counts = {k: sum(r["tier"] == k for r in rows) for k in TIERS}
    csv_b64 = base64.b64encode(out.getvalue().encode("utf-8")).decode("ascii")
    return rows, skipped, counts, csv_b64


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"tiers": TIERS, "heic": classifier.HEIC_SUPPORTED, "species_on": classifier.SPECIES_ENABLED,
           "species_names": classifier.SPECIES_NAMES,
           "likely": classifier.LIKELY_THRESHOLD, "possible": classifier.POSSIBLE_THRESHOLD}
    if request.method == "POST":
        if request.form.get("mode") == "batch":
            files = [f for f in request.files.getlist("photos") if f and f.filename]
            if not files:
                ctx["error"] = "Please choose some photos first."
            else:
                rows, skipped, counts, csv_b64 = check_batch(files)
                ctx.update(batch=rows, skipped=skipped, counts=counts, csv_b64=csv_b64)
        else:
            f = request.files.get("photo")
            if f and f.filename:
                try:
                    ctx["single"] = check_one(f)
                except Exception as e:
                    ctx["error"] = f"Something went wrong processing that image: {e}"
            else:
                ctx["error"] = "Please choose an image file first."
    return render_template("index.html", **ctx)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
