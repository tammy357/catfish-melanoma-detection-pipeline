"""
Brown Bullhead Catfish Melanoma Detector
------------------------------------------
Gradio app, deployed on Render as a plain Docker web service.

No @spaces.GPU decorator needed here (that was HF Spaces ZeroGPU-specific).
Render's free/basic tiers are CPU-only, which is fine -- resnet34 inference
on a single image is fast enough on CPU.
"""

import gradio as gr
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from fastai.vision.all import load_learner
import io
import os

MODEL_PATH = "best_cleaned_model.pkl"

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


def predict_and_explain(img):
    if img is None:
        return "No image provided", None

    device = "cpu"
    learn.model.to(device)

    img = img.convert("RGB")
    pred_class, pred_idx, probs = learn.predict(np.array(img))
    confidence = float(probs[pred_idx].item())

    dl = learn.dls.test_dl([np.array(img)])
    x, = dl.one_batch()
    x = x.to(device)

    cam = gradcam.generate(x, pred_idx.item())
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
    overlay_img = Image.open(buf)

    label = f"{str(pred_class)} ({confidence:.0%} confidence)"

    h, w = cam.shape
    center_region = cam[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    center_share = float(center_region.sum() / (cam.sum() + 1e-8))
    if center_share < 0.35:
        label += (
            "\n\nNote: the model's attention (see heatmap) is concentrated away "
            "from the center of the image. In this project's own testing, this "
            "pattern was associated with a higher chance of an incorrect prediction "
            "-- treat this result with extra caution."
        )

    return label, overlay_img


demo = gr.Interface(
    fn=predict_and_explain,
    inputs=gr.Image(type="pil", label="Upload a catfish photo"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Image(label="Grad-CAM: where the model is looking"),
    ],
    title="Brown Bullhead Catfish Melanoma Detector",
    description=(
        "Upload a photo of a brown bullhead catfish to get a Diseased / Healthy "
        "prediction, along with a heatmap showing which part of the image the "
        "model focused on.\n\n"
        "This is a research prototype, not a diagnostic tool. Cross-validated "
        "accuracy is approximately 77-81% on a small (124-image) dataset -- see "
        "the full write-up and code in the accompanying repository for the "
        "complete methodology, known limitations, and interpretability analysis."
    ),
    article="Built with fastai (resnet34) + Grad-CAM. Model, code, and full report: see the linked GitHub repository.",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
