"""
Brown Bullhead Catfish Melanoma Detector -- Flask version, v2
------------------------------------------------------------
Improvements over the base version:
  1. Uncertainty band: predictions with confidence below a threshold are
     flagged "Uncertain -- recommend manual review" rather than forced
     into Diseased/Healthy. Threshold chosen from this project's own
     finding that low-confidence predictions correlated with errors.
  2. Test-time augmentation (TTA): each image is evaluated multiple times
     with small augmentations (flips/rotations) and predictions are
     averaged, improving robustness to framing/orientation on new photos.
  3. Basic out-of-distribution guard: if neither class receives reasonable
     confidence even after TTA, the app flags the image as possibly not
     a clear photo of a catfish, rather than confidently guessing.
"""

import os
import io
import base64

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastai.vision.all import load_learner, PILImage
from flask import Flask, request, render_template

MODEL_PATH = "best_cleaned_model.pkl"

# Below this confidence, flag the result as uncertain rather than asserting
# Diseased/Healthy. Chosen based on observing errors in the 53-68% range
# during this project's own Grad-CAM audit.
UNCERTAINTY_THRESHOLD = 0.65

# If even the best TTA-averaged confidence is below this, the image may not
# be a clear/typical catfish photo at all.
OOD_THRESHOLD = 0.55

app = Flask(__name__)

learn = load_learner(MODEL_PATH)
learn.model.eval()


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


def _tta_augmented_versions(img: Image.Image):
    """Yield the original image plus a few simple augmented copies."""
    yield img
    yield img.transpose(Image.FLIP_LEFT_RIGHT)
    yield img.rotate(10, expand=False, fillcolor=(255, 255, 255))
    yield img.rotate(-10, expand=False, fillcolor=(255, 255, 255))


def predict_with_tta(img: Image.Image):
    """Average predictions across a few augmented views of the same image."""
    all_probs = []
    for variant in _tta_augmented_versions(img):
        _, _, probs = learn.predict(np.array(variant))
        all_probs.append(probs.numpy())
    mean_probs = np.mean(all_probs, axis=0)
    pred_idx = int(np.argmax(mean_probs))
    pred_class = learn.dls.vocab[pred_idx]
    confidence = float(mean_probs[pred_idx])
    return pred_class, pred_idx, confidence


def predict_and_explain(img: Image.Image):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    learn.model.to(device)

    img = img.convert("RGB")

    pred_class, pred_idx, confidence = predict_with_tta(img)

    # Grad-CAM still computed on the original (non-augmented) image, since
    # that's what a viewer is actually looking at.
    dl = learn.dls.test_dl([np.array(img)])
    x, = dl.one_batch()
    x = x.to(device)

    cam = gradcam.generate(x, pred_idx)
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    ax.imshow(cam_resized, cmap="jet", alpha=0.45)
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    overlay_b64 = base64.b64encode(buf.read()).decode("utf-8")

    # Out-of-distribution guard: even the winning class isn't confident.
    if confidence < OOD_THRESHOLD:
        label = "Unclear result"
        caveat = (
            "The model isn't confident in either prediction for this image "
            "(best guess only {:.0%} confidence, even after averaging across "
            "several views of it). This may mean the photo doesn't clearly "
            "show a catfish, is heavily obscured, or is a genuinely ambiguous "
            "case. Treat any result here as unreliable.".format(confidence)
        )
        return label, overlay_b64, caveat

    # Uncertainty band: a real prediction, but not confident enough to trust
    # without a caveat.
    label = f"{str(pred_class)} ({confidence:.0%} confidence)"
    caveat = None

    if confidence < UNCERTAINTY_THRESHOLD:
        caveat = (
            "This prediction has relatively low confidence. In this "
            "project's own testing, predictions in this confidence range "
            "were more likely to be wrong -- treat this result as a "
            "starting point for manual review, not a firm answer."
        )
    else:
        h, w = cam.shape
        center_region = cam[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        center_share = float(center_region.sum() / (cam.sum() + 1e-8))
        if center_share < 0.35:
            caveat = (
                "Note: the model's attention (see heatmap) is concentrated "
                "away from the center of the image. In this project's own "
                "testing, this pattern was associated with a higher chance "
                "of an incorrect prediction -- treat this result with extra "
                "caution."
            )

    return label, overlay_b64, caveat


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    overlay_b64 = None
    caveat = None
    error = None

    if request.method == "POST":
        file = request.files.get("photo")
        if file and file.filename:
            try:
                img = Image.open(file.stream)
                result, overlay_b64, caveat = predict_and_explain(img)
            except Exception as e:
                error = f"Something went wrong processing that image: {e}"
        else:
            error = "Please choose an image file first."

    return render_template(
        "index.html",
        result=result,
        overlay_b64=overlay_b64,
        caveat=caveat,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
