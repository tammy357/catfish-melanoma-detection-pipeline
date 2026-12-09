# Catfish Melanoma Detection Pipeline

An image classifier for detecting transmissible melanoma in brown bullhead
catfish from photographs, built as a lightweight field-identification aid.

The current model (v3) is built to screen wild photos, such as those posted
by anglers or sent in by the public. It sorts photos into three groups so
that a person looks at the likeliest cases first: likely signs of melanoma,
possible signs, or no signs detected. It is a screening aid, not a diagnosis:
someone should check every photo it flags.

Two more tools help with surveys of photos posted online:

- **A species check** names the most likely of six species: brown, black and
  yellow bullhead, channel catfish, burbot and brindled madtom. Photos online
  are often given the wrong species, and burbot and madtoms have natural
  mottling that can look like melanoma.
- **An iNaturalist scanner** checks recent observations from a place and
  date range and lists the likeliest cases, with links and photo credits.

See **REPORT.md** for the full write-up: methodology, a significant
data-confound investigation, model performance, interpretability (Grad-CAM)
analysis, external validation, two rounds of a fish-cropping improvement, an
ensembling experiment, retraining on wild photos (v3), the species check, and
known limitations.

## Try the live demo

Upload one photo to get its group, its score, its likely species and a
Grad-CAM heatmap showing where the model saw signs of melanoma. Or upload a
batch of photos and get them back sorted from most to least likely, with a CSV
to download. Note: a brief confirmation page may appear first (ngrok free
tier); just click through it.

## Dataset

Raw training images are not included in this repository.

v3 was trained on the lab photos used for earlier versions, wild photos of
diseased fish, and 254 openly licensed iNaturalist photos of healthy brown
bullheads (CC BY, CC BY-NC and CC0). The species check was trained on
iNaturalist photos under the same three licences. Because many of those photos
are CC BY-NC, please use both models for non-commercial purposes only.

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
ranked from most to least likely, with each photo's score, group and species.
It uses the same models and scoring as the app, and takes about a second per
photo (0.8 seconds with both models on two CPU cores).

Photos saved from fishing apps such as Fishbrain can be checked this way:
save them into a folder and run the command above. (This repository does not
collect photos from fishing apps itself.)

## The species check

Every result from the app, `triage_folder.py` and `scan_inaturalist.py` also
says which of six species the fish most likely is: brown, black or yellow
bullhead, channel catfish, burbot or brindled madtom. It never hides a photo
or changes its melanoma score. The answer is one of:

- **a bullhead species**, such as "Brown bullhead (84%)", when the three
  bullheads together are at least 60% likely and one of them is at least 80%;
- **"Bullhead, species unclear"**, with the three bullheads' shares, when the
  fish is likely a bullhead but the model can't say which;
- **channel catfish, burbot or brindled madtom**, only when the model is at
  least 90% sure, with a note: these species have natural spots or mottling,
  the melanoma model has only been tested on bullheads, and melanoma's dark
  patches can also make a bullhead look like them, so check the species
  yourself;
- **"Species unclear"**, with the two likeliest answers, otherwise. One of the
  two is then always a channel catfish, burbot or madtom, so this answer gets
  a note too: if the fish is that species, treat the melanoma score as a rough
  guide, and please check the species yourself.

How well it works, on 492 iNaturalist photos from 347 observers it never saw
in training: it put 411 (84%) in the right broad group (bullhead, channel
catfish, burbot or madtom), but its single most likely species was right for
only 329 (67%), because brown, black and yellow bullheads are hard to tell
apart in photos. With the rules above, a bullhead species it names is right
about three times in four (71 of 93), and it gave the "looks like another
species" note to 5 of 248 bullheads. A first version, trained on iNaturalist
photos alone, read melanoma's black blotches as the markings of spotted
species: it put a third of the diseased fish in the wild photo set outside
the bullheads. The
version in the app also learned from photos of diseased bullheads; of 73
wild photos of diseased fish that it had not seen, it gave that note to one. See
REPORT.md (round 4) for the details. Since round 5, "species unclear" answers
carry a note too, which also goes on 30 more of those 248 bullheads and on 15
of the 80 photos of diseased fish in the wild set.

The species model is `app/best_species.pkl`. Without that file the app and
the tools still run, without the species check.

### Channel catfish, burbot and madtoms

The melanoma model has only been tested on bullheads. Whether it can spot
melanoma in these three species can't be tested yet, because there are no
confirmed photos to test it on: so far the transmissible melanoma has been
described only in brown bullheads, and a search of PubMed and the web found
no reported melanoma in channel catfish or burbot (REPORT.md, round 5).

What can be measured is how often it raises an alert on fish of these species
that look healthy. On openly licensed iNaturalist photos that the melanoma
model never saw in training:

| Species | Photos | "Likely" | "Possible" or "likely" |
|---|---|---|---|
| Brown bullhead | 451 | 7% | 14% |
| Channel catfish | 500 | 13% | 23% |
| Burbot | 500 | 5% | 13% |
| Brindled madtom | 305 | 4% | 7% |

So on channel catfish it raises an alert on about one photo in four, more
often than on brown bullheads; on burbot about as often; on madtoms less.
None of the 92 channel catfish and burbot photos scored "likely" showed
melanoma-like lesions when checked by eye. The species note now goes on 85%
to 92% of held-out photos of these three species, up from 49% to 64% before
"species unclear" answers carried it.

## Scanning iNaturalist for possible cases

From the `app` folder:

    python3 scan_inaturalist.py --place "Nova Scotia" --since 2026-06-01 --out scan_ns

This finds observations of bullheads, channel catfish and burbot from that
place since that date, downloads up to three photos of each, checks them, and
writes:

- `scan_ns/scan.csv`: every observation, most likely first, with its score,
  group, species check, link, licence and photo credit
- `scan_ns/review.html`: the likely and possible ones, with photos and links
  to open on iNaturalist
- `scan_ns/photos/`: the downloaded photos

Useful options: `--until 2026-08-31` (last date), `--taxa "Ameiurus,Lota lota"`
(scientific names), `--max-obs 500` (default 200, newest first),
`--quality research` (default: research-grade and needs-ID observations), and
`--place-id` if a place name is ambiguous. Only openly licensed photos are
downloaded unless you add `--all-licences`; photos under "all rights reserved"
are then checked too, but should not be reused or shared. The scanner needs an
internet connection and pauses between requests, as iNaturalist asks. With
up to three photos checked per observation, 200 observations take roughly 10
to 15 minutes.

## Running the tests

From the repository folder, after `git lfs pull`:

    python3 -m unittest discover -s tests

The tests use made-up images and a pretend iNaturalist, so they need no
internet and no fish photos. They check that the tools run and write what
they should, not how accurate the models are.

## Running the full pipeline notebook

Open catfish_melanoma_pipeline.ipynb in Google Colab (recommended, free GPU):
https://colab.research.google.com

The notebook is self-contained. It assumes your raw dataset is on Google Drive
at catfish_project/catfish_data/; adjust the RAW_DATA path near the top if
your folder structure differs.

The scripts used to retrain and test v3 are in `training/`
(`train_with_wild.py` and `evaluate_wild.py`); they need the wild photo
dataset, which is not included here. The species check was made with
`fetch_species_photos.py` (downloads the iNaturalist photos),
`train_species.py` and `evaluate_species.py`.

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
