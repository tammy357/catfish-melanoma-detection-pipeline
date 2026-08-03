# Catfish Melanoma Detection Pipeline

An image classifier for detecting transmissible melanoma in brown bullhead
catfish from photographs, built as a lightweight field-identification aid.
Built as a side project following the AI x Cancer Omics Hackathon 2026
(track ST09, Murchison lab / Cambridge).

See **REPORT.md** for the full write-up: methodology, a significant
data-confound investigation, model performance, interpretability (Grad-CAM)
analysis, external validation, two rounds of a fish-cropping improvement, an
ensembling experiment, and known limitations.

## Try the live demo

**https://employee-henchman-appraiser.ngrok-free.dev**

Upload a catfish photo to get a Diseased/Healthy prediction with a Grad-CAM
heatmap showing where the model is looking. Note: a brief confirmation page
may appear first (ngrok free tier) -- just click through it.

## Dataset

Raw training images are not included in this repository. The dataset was
provided by the Murchison lab (Cambridge) as part of the AI x Cancer Omics
Hackathon 2026 (track ST09). Please contact the lab directly for access to
the original images.

## Cloning this repository

You will need Git and Git LFS installed:
- Git: https://git-scm.com/downloads
- Git LFS: https://git-lfs.github.com

Then run:

    git clone https://github.com/tammy357/catfish-melanoma-detection-pipeline.git
    cd catfish-melanoma-detection-pipeline
    git lfs pull

The git lfs pull step is important -- it downloads the actual model file
(~87MB). Without it the model file will appear as a small placeholder and
the app will not work.

## Running the demo app locally

You will need Python 3.10 or 3.11 (https://www.python.org/downloads/).

    cd app
    pip3 install -r requirements.txt
    python3 app.py

Then open http://localhost:7860 in your browser.

Important: requires fastai==2.7.19 specifically (pinned in requirements.txt).
Newer fastai releases (2.8.x) have a confirmed incompatibility with how this
model was exported and will throw an error on startup.

## Running the full pipeline notebook

Open catfish_melanoma_pipeline.ipynb in Google Colab (recommended, free GPU):
https://colab.research.google.com

The notebook is self-contained. It assumes your raw dataset is on Google Drive
at catfish_project/catfish_data/ -- adjust the RAW_DATA path near the top if
your folder structure differs.

## Model summary

| Model | Cross-validated accuracy | Notes |
|---|---|---|
| Balanced dataset (pre-cropping) | 81.4% +/- 6.0% | Highest mean, but variable |
| Cropped v1 (cleaned) | 77.5% +/- 9.2% | Fixed background-attention issue, but variable |
| Cropped v2 (recommended) | 76.6% +/- 2.8% | Most stable -- used in the demo app |

See REPORT.md for the full reasoning behind these numbers, including why
mean accuracy alone does not tell the whole story here.
