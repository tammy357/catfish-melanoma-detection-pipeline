# Catfish Melanoma Detection Pipeline

An image classifier for detecting transmissible melanoma in brown bullhead
catfish from photographs, built as a lightweight field-identification aid.

See **`REPORT.md`** for the full write-up: methodology, a significant
data-confound investigation, model performance, interpretability (Grad-CAM)
analysis, external validation, two rounds of a fish-cropping improvement, an
ensembling experiment, and known limitations.

## Repository structure

```
├── REPORT.md                              -- full write-up, start here
├── notebooks/
│   └── catfish_melanoma_pipeline.ipynb    -- full pipeline (data prep,
│                                              training, cross-validation,
│                                              Grad-CAM, cropping experiments,
│                                              ensembling)
├── ensemble_eval.py                       -- standalone script to ensemble
│                                              two trained models
├── models/                                -- trained model checkpoints (.pth)
├── figures/                               -- confusion matrices, Grad-CAM
│                                              overlays, confound investigation
│                                              plots
└── app/                                   -- deployable demo (Flask)
    ├── app.py
    ├── requirements.txt
    ├── templates/index.html
    └── best_v2_model.pkl                  -- exported model used by the app
                                               (the "v2" multi-point SAM crop +
                                               automated QA model -- see
                                               REPORT.md for why this one was
                                               chosen as the recommended
                                               single model)
```

## Running the demo app

The app lets you upload a catfish photo and get a Diseased/Healthy prediction
with a Grad-CAM heatmap, an uncertainty flag on low-confidence predictions,
and a basic out-of-distribution guard for unclear photos.

```bash
cd app
pip3 install -r requirements.txt
python3 app.py
```

Then open **http://localhost:7860** in a browser.

Notes:
- The `best_v2_model.pkl` file is tracked via **Git LFS** (it's ~87MB). If you
  clone this repo and the file looks tiny (a few hundred bytes instead of
  ~87MB), you need Git LFS installed:
  ```bash
  brew install git-lfs      # or see git-lfs.github.com for other platforms
  git lfs install
  git lfs pull
  ```
- Requires `fastai==2.7.19` / `fastcore==1.7.29` specifically (pinned in
  `requirements.txt`) — newer fastai releases (2.8.x) have a confirmed
  incompatibility with how this model was exported.

## Running the full pipeline notebook

Open `notebooks/catfish_melanoma_pipeline.ipynb` in Google Colab (recommended,
for free GPU access) or a local Jupyter environment with a GPU.

The notebook is self-contained and includes:
1. Setup (package version pins — see the note in the notebook's first
   section about a confirmed fastai/fastcore compatibility bug)
2. Data preparation and the collection-date confound investigation
3. Balancing the dataset to remove the confound
4. Training and 5-fold cross-validation
5. Grad-CAM interpretability analysis
6. External validation on out-of-distribution images
7. Two rounds of SAM-based fish cropping, with cross-validation for each
8. An ensembling experiment combining the two cropped models

It assumes your raw dataset is available on Google Drive at
`catfish_project/catfish_data/` — adjust the `RAW_DATA` path near the top if
your folder structure differs.

## Model summary

| Model | Cross-validated accuracy | Notes |
|---|---|---|
| Balanced dataset (pre-cropping) | 81.4% ± 6.0% | Highest mean accuracy, but higher variance |
| Cropped v1 (cleaned) | 77.5% ± 9.2% | Fixed a background-attention issue (Grad-CAM), but highly variable |
| **Cropped v2 (multi-point + automated QA)** | **76.6% ± 2.8%** | **Recommended**: most stable/reliable, used in the deployed app |

See `REPORT.md` for the full reasoning behind these numbers, including why
mean accuracy alone doesn't tell the whole story here.
