# Catfish Melanoma Detection Pipeline

An image classifier for detecting transmissible melanoma in brown bullhead
catfish from photographs, built as a lightweight field-identification aid.

The current model (v3) is built to screen wild photos, such as those posted
by anglers or sent in by the public. It sorts photos into three groups so
that a person looks at the likeliest cases first: likely signs of melanoma,
possible signs, or no signs detected. It is a screening aid, not a diagnosis:
someone should check every photo it flags.

See **REPORT.md** for the full write-up: methodology, a significant
data-confound investigation, model performance, interpretability (Grad-CAM)
analysis, external validation, two rounds of a fish-cropping improvement, an
ensembling experiment, retraining on wild photos (v3), and known limitations.

## Try the live demo

Upload one photo to get its group, its score and a Grad-CAM heatmap showing
where the model saw signs of melanoma. Or upload a batch of photos and get them
back sorted from most to least likely, with a CSV to download. Note: a brief
confirmation page may appear first (ngrok free tier); just click through it.

## Dataset

Raw training images are not included in this repository.

v3 was trained on the lab photos used for earlier versions, wild photos of
diseased fish, and 254 openly licensed iNaturalist photos of healthy brown
bullheads (CC BY, CC BY-NC and CC0). Because some of those photos are CC BY-NC,
please use the v3 model for non-commercial purposes only.

## Cloning this repository

You will need Git and Git LFS installed:
- Git: https://git-scm.com/downloads
- Git LFS: https://git-lfs.github.com

Then run:

    git clone https://github.com/tammy357/catfish-melanoma-detection-pipeline.git
    cd catfish-melanoma-detection-pipeline
    git lfs pull

The git lfs pull step is important: it downloads the actual model files
(about 87MB each). Without it the model files will appear as small
placeholders and the app will not work.

## Running the demo app locally

You will need Python 3.10 or 3.11 (https://www.python.org/downloads/).

    cd app
    pip3 install -r requirements.txt
    python3 app.py

Then open http://localhost:7860 in your browser.

Important: requires fastai==2.7.19 specifically (pinned in requirements.txt).
Newer fastai releases (2.8.x) have a confirmed incompatibility with how these
models were exported and will throw an error on startup.

The app uses v3 (`app/best_v3_wild.pkl`). To run it with the previous model
instead, start it with `MODEL_PATH=best_v2_model.pkl python3 app.py`; the
group cut-offs were set for v3, though.

iPhone photos (.HEIC) work once `pillow-heif` is installed (it is in
requirements.txt).

## Checking a whole folder of photos

From the `app` folder:

    python3 triage_folder.py PATH/TO/PHOTOS --out triage.csv

This checks every photo in the folder and its subfolders and writes a CSV
ranked from most to least likely, with each photo's score and group. It uses
the same model and scoring as the app, and takes about a second per photo on
a laptop.

## Running the full pipeline notebook

Open catfish_melanoma_pipeline.ipynb in Google Colab (recommended, free GPU):
https://colab.research.google.com

The notebook is self-contained. It assumes your raw dataset is on Google Drive
at catfish_project/catfish_data/; adjust the RAW_DATA path near the top if
your folder structure differs.

The scripts used to retrain and test v3 are in `training/`
(`train_with_wild.py` and `evaluate_wild.py`); they need the wild photo
dataset, which is not included here.

## Model summary

On lab photos (earlier models):

| Model | Cross-validated accuracy | Notes |
|---|---|---|
| Balanced dataset (pre-cropping) | 81.4% +/- 6.0% | Highest mean, but variable |
| Cropped v1 (cleaned) | 77.5% +/- 9.2% | Fixed background-attention issue, but variable |
| Cropped v2 | 76.6% +/- 2.8% | Most stable lab model; the app used it until v3 |

On wild photos that neither v2 nor v3 was trained on (31 photos of diseased
fish, 121 healthy iNaturalist photos), scoring each photo the way the app does:

| | v2 | v3 (in the app) |
|---|---|---|
| Diseased fish flagged at the 0.5 cut-off | 26 of 31 (84%) | 19 of 31 (61%) |
| Healthy fish flagged at the 0.5 cut-off | 43 of 121 (36%) | 5 of 121 (4%) |
| AUC (how well scores separate the two) | 0.83 (0.74 to 0.92) | 0.89 (0.82 to 0.96) |

v2 flagged so many healthy wild fish that it could not be used to screen wild
photos. v3 rarely raises a false alarm but misses more diseased fish at the
0.5 cut-off, so the app also shows a "possible" group from a score of 0.25.
See REPORT.md (round 3) for how v3 was trained and tested, and for the caveats.
