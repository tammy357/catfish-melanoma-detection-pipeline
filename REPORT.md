# Catfish Melanoma Detection — Analysis Report

## Overview
An image classifier for detecting transmissible melanoma in brown bullhead catfish
from photographs, built as a lightweight field-identification aid. This report
documents the full pipeline: data preparation, a significant confound discovered
and corrected mid-project, model performance, interpretability analysis, external
validation, two rounds of a fish-cropping improvement, an ensembling experiment,
and the deployed demo application.

## Dataset
- 200 images total: 90 diseased / 110 healthy
- Images sourced from two collection sessions (dated in filenames): July 8 and July 9
- All images resized/processed to 224px for training (resnet34, fastai, transfer learning)

## A significant confound: collection-session leakage

Initial training on the full dataset achieved ~75-80% accuracy. However, inspection
of misclassified images revealed that the two collection dates corresponded to two
visually distinct photography styles — July 8 images were predominantly studio-style
(gloved hands, lab towel background, specimen tags), while July 9 images were mostly
field-style (outdoor settings, bare hands, natural light). Critically, disease label
was correlated with collection date: 74% of diseased images were from July 8, while
65% of healthy images were from July 9.

**Test**: a classifier trained purely to predict collection date (not disease status)
achieved 82.5% accuracy at full resolution — confirming the two sessions are reliably
distinguishable by background/style alone, independent of any disease signal.

**Fix**: the dataset was rebalanced so each collection date contains equal numbers of
diseased and healthy images (124 images total: 39+23 diseased, 39+23 healthy, split
evenly across July 8/July 9). This removes date as a predictive shortcut.

## Model performance (post-correction, pre-cropping)

5-fold stratified cross-validation on the balanced dataset:
- **Mean accuracy: 81.4% ± 6.0%**
- **Mean F1: 81.1% ± 6.4%**

A single held-out validation split (used for interpretation) achieved 83.3%
accuracy, 87.5% precision, 70.0% recall on the diseased class — high precision
but comparatively conservative (missing more true diseased cases than ideal).

## Interpretability: Grad-CAM analysis (original model)

Grad-CAM was used to visualize which image regions drove each prediction. Across
12 validation images (all 4 errors + 8 correct predictions):

- **9/12 (75%) showed attention correctly localized to the fish's body/pigmentation**
- **3/12 showed attention on handling context (gloves, hands) or background rather than the fish**
- All 3 off-target attention cases were misclassifications

**Finding**: the model's errors were substantially explained by attention drifting
to incidental photographic context rather than the animal itself, suggesting the
~81% accuracy figure likely somewhat overstated real-world reliability.

## External validation (original model)

Three images not sourced from the training data were tested: 2/3 correct. The
error (a raised nodular lesion presentation, visually distinct from most training
examples) showed attention on background rather than the fish, consistent with
the pattern found internally.

## Improvement round 1: fish-region cropping (SAM, v1)

[Segment Anything (SAM)](https://segment-anything.com/) was used with a single
center-point prompt to crop each training image to the fish, removing background
from the classifier's input entirely.

**Issue found**: a naive single-point prompt occasionally selected the wrong
object. 7 clearly-broken tiny crops were caught by a size/aspect heuristic; 1
further crop (fingers only, no fish) was caught by manual review. All 8 were
replaced with their original, uncropped images.

**Result (v1, cleaned)**: single-split accuracy 81.8%, F1 80.0%, more balanced
precision/recall (81.7%/81.7%) than the original model. Grad-CAM re-audit showed
**11/11 (100%) on-fish attention** — the off-target attention problem was fixed.

**However**, re-running 5-fold cross-validation on this cleaned v1 dataset gave
**77.5% ± 9.2% accuracy** — lower, and notably *more variable*, than the
pre-cropping figure (81.4% ± 6.0%). Cropping fixed interpretability without
improving (rigorously-measured) accuracy.

## Improvement round 2: fish-region cropping (SAM, v2 — multi-point + automated QA)

To address v1's reliance on manual crop review, the cropping pipeline was
rebuilt with two changes:
1. **Multi-point prompting**: 5 candidate points per image (not just center),
   keeping whichever produces SAM's own highest-confidence mask.
2. **Automated sanity checks**: masks covering an implausibly small (<3%) or
   large (>85%) share of the image are automatically rejected, rather than
   relying on manual visual review to catch them after the fact.

**Result**: 111/124 images cropped successfully automatically; 13 were flagged
and rejected by the automated check, then restored from their originals (no
manual inspection needed to catch these, unlike v1).

**Cross-validation on v2**: **76.6% ± 2.8% accuracy**, F1 77.8% ± 2.8%.

**This is the key finding of the cropping work**: v2's mean accuracy is close
to v1's (76.6% vs 77.5%), but the **variance is dramatically tighter** (±2.8%
vs ±9.2%, and vs ±6.0% for the original pre-cropping model). Fold accuracies
for v2 ranged only 72.0–80.0%, versus v1's wide 68.0–91.7% swing. A more
careful, automated cropping pipeline produced a **substantially more stable,
reliable model**, even though it did not improve the mean accuracy figure.

Error confidences on v2 also trended lower/more uncertain (53–68% on 3 of 4
validation errors) rather than confidently wrong, which is a more useful
failure mode in practice — the model is "unsure" rather than "confidently
mistaken" on most of its mistakes.

## Ensembling: v1 and v2 combined

Given v1 and v2 were built from differently-processed crops of the same
underlying images, their predictions were averaged (equal weight) on a shared
validation split, to test whether they make partially independent errors.

| | Accuracy (single split, n=24) |
|---|---|
| v1 (uncleaned crop) alone | 91.7% (22/24) |
| v2 (sanity-checked crop) alone | 87.5% (21/24) |
| **Ensemble (v1 + v2 averaged)** | **95.8% (23/24)** |

The two models disagreed on 3 images; the ensemble picked the correct answer
on **all 3**, since the correct model's confidence outweighed the incorrect
one's in each case. This suggests the two cropping approaches produce
genuinely different, partially independent models rather than near-duplicates.

**Caveat**: this is a single 24-image validation split, not cross-validated —
one flipped prediction would move this number by ~4%. The qualitative finding
(ensembling corrects some individual-model errors) is the useful takeaway; the
specific 95.8% figure should not be treated as a precise, final number without
a full cross-validated re-evaluation.

**Note**: an ensemble of the *original* (pre-cropping) model with a cropped
model was also planned, but the original model's checkpoint was lost to a
Colab session disconnect and not re-trained for this comparison. This remains
an open, easily-repeatable next step (see below).

## Improvement round 3: retraining on wild photos (v3)

**Why.** All earlier models were trained on lab photos. On wild photos (fishing
apps, iNaturalist, reports sent to researchers) v2 flagged 154 of 376 healthy
brown bullheads (41%) as diseased, so it could not be used to screen photos
from the wild, which is the main use the tool is wanted for.

**Data.**
- 117 wild photos of diseased fish, labelled by eye with a confidence tier and
  split so that no photographer or fish appears on both sides: 79 for training
  and 38 for testing.
- 688 research-grade, openly licensed iNaturalist photos of brown bullhead,
  labelled by eye before any model scored them: 376 healthy, 15 unclear and 297
  excluded (unreadable, fry and fingerlings, birds eating a bullhead, other
  species, other wounds). The healthy ones were split by observer: 254 for
  training and 122 for testing.
- The 200 lab images. Matching image features (ORB with RANSAC) against every
  wild and iNaturalist photo showed that 27 of them are copies: 24 of wild
  photos, all filed as diseased (6 of them wild test photos, and 1 a channel
  catfish), and 3 of iNaturalist photos filed as healthy. All 27 were left out
  of training, which leaves 173 lab images (66 diseased, 107 healthy).

**Training.** resnet34 with fastai 2.7.19, one epoch with the body frozen and
then six more, using the same image sizes and augmentation as before, on full
images (no SAM cropping). It starts from v2's weights rather than ImageNet's,
because the ImageNet weights could not be downloaded in the environment used.
So v3 is v2 retrained with the wild and iNaturalist photos added. Training
took about 9 minutes on two CPU cores.

**Test.** Both models were scored the way the app scores a photo (the average
of four views: original, mirror image and ±10° rotations). Because v2 had seen
copies of some wild photos in its lab training data, and v3 starts from v2,
the comparison leaves out the 7 test photos from the 4 observations involved.

| On photos neither model trained on | v2 | v3 |
|---|---|---|
| Diseased flagged at 0.5 (31 photos, 22 photographers) | 26 (84%, 95% CI 67 to 93%) | 19 (61%, 44 to 76%) |
| Healthy iNaturalist flagged at 0.5 (121 photos, 37 observers) | 43 (36%, 28 to 44%) | 5 (4%, 2 to 9%) |
| Healthy wild photos flagged at 0.5 | 3 of 6 | 1 of 6 |
| AUC, with 95% interval from resampling groups | 0.83 (0.74 to 0.92) | 0.89 (0.82 to 0.96) |
| Diseased flagged when 10% of healthy are flagged | 15 of 31 | 22 of 31 |

**What this shows.**
- v3 separates diseased from healthy wild photos better than v2, but the
  intervals overlap: with 31 diseased and 121 healthy test photos, the gain is
  suggestive rather than settled.
- At the 0.5 cut-off v3 trades v2's false alarms for misses. For screening,
  the app therefore shows a second, "possible" group from a score of 0.25. On
  the test photos that group held 3 more of the 31 diseased fish and 5 more of
  the 127 healthy photos. That cut-off was read from the test photos
  themselves, so it is provisional and should be re-checked on new photos.
- On the excluded iNaturalist photos (unreadable, fry, birds and so on), v3
  flags 17 of 297 where v2 flagged 180.

**A correction to earlier wild-photo results.** Because the lab set held copies
of 23 wild photos, some earlier wild-photo figures for v2 included photos it
had been trained on. On the test observations it had never seen, v2 flagged
26 of 31, the same rate as before, so those figures stand.

## Deployed demo application

A demo app was built in Flask with plain HTML, chosen after a Gradio-based
version hit several confirmed upstream bugs across multiple Gradio releases
when deployed on Hugging Face Spaces. With v3 it works as a screening aid:

1. **Three groups instead of Diseased/Healthy**: a score of 0.5 or more is
   "likely signs of melanoma: please review", 0.25 to 0.5 is "possible signs:
   worth a look", and below 0.25 is "no signs detected". These replace v2's
   uncertainty band and out-of-distribution guard, whose cut-offs were
   measured on v2.
2. **Batch checking**: many photos can be uploaded at once and come back
   sorted from most to least likely, with a CSV to download. The same check
   runs on a whole folder from the command line (`app/triage_folder.py`).
3. **Test-time augmentation (TTA)**: each photo is scored across 4 views
   (original, mirror image, ±10° rotation) and the scores are averaged. The
   app and the evaluation share this code (`app/classifier.py`), so the app's
   scores match the tested ones.
4. **Upright photos and iPhone files**: the rotation stored in a phone photo
   is applied before scoring, and .HEIC photos are read when `pillow-heif` is
   installed.

For a single photo the app also shows a Grad-CAM heatmap of the parts that
pushed the score towards melanoma, so a user can check whether the model was
looking at the fish before trusting the result.

## Summary table

| Stage | Accuracy (5-fold CV, mean ± std) | Off-fish attention |
|---|---|---|
| Raw dataset (confounded) | ~75–80% (single split, not cross-validated) | not checked |
| Balanced dataset (pre-cropping) | **81.4% ± 6.0%** | 3/12 (25%) |
| Cropped v1 (cleaned) | 77.5% ± 9.2% | 0/12 |
| **Cropped v2 (multi-point + automated QA)** | **76.6% ± 2.8%** | not re-audited visually, but error confidences trend lower/more uncertain |
| Ensemble (v1 + v2) | 95.8% (single split, n=24, not cross-validated) | n/a |
| v3 (retrained on wild photos) | not cross-validated; on held-out wild photos, 19 of 31 diseased and 5 of 121 healthy flagged at 0.5 (AUC 0.89) | not audited |

**Bottom line**: mean accuracy stayed roughly flat (~77–81%) across all
cropping variants within overlapping uncertainty ranges. The real gains from
this work were in **reliability and interpretability**: v2's tighter variance
means the model's real-world accuracy is more predictable, and the ensemble
result suggests further, low-effort accuracy gains are available by combining
models built from different preprocessing choices.

## Limitations
- Small dataset (124 balanced images) — cross-validation variance is real and
  substantial even after improvements (±2.8–9.2%)
- Only one confound (collection date) was identified and corrected; others may exist
- Reduced reliability on lesion presentations underrepresented in training data
  (e.g. raised nodular lesions vs. flat pigmented patches)
- The ensemble result is from a single small validation split, not
  cross-validated, and should be treated as a preliminary, promising signal
  rather than a confirmed effect size
- The original (pre-cropping) model's checkpoint was lost mid-project to a
  session disconnect, preventing an ensemble comparison against it specifically
- v3's test set is small (31 diseased photos from 22 photographers), and its
  labels were assigned by eye from photos, not confirmed by histology
- v3 was trained on the full lab set rather than the date-balanced one. After
  the copies were removed, studio-style lab photos are still more often
  diseased (59 of 98), so v3 may over-flag studio photos of healthy fish. It
  has been tested on wild photos only
- v3 misses some fish that v2 caught, including small or faint lesions and a
  black bullhead with blotches; the "possible" cut-off (0.25) is provisional
- Only brown bullheads were tested; the model has no species check

## Files in this repository
- `catfish_melanoma_pipeline.ipynb`: full pipeline for the lab models: data
  prep, confound discovery and correction, training, cross-validation,
  Grad-CAM, external validation, SAM cropping (v1 and v2), and
  cross-validation for each stage
- `ensemble_eval.py`: standalone script to ensemble two trained models and
  compare accuracy against each individually
- `app/`: the Flask demo application. `app.py` (web app with single-photo and
  batch checks), `classifier.py` (model loading, four-view scoring and the
  groups), `triage_folder.py` (the batch check for a folder),
  `best_v3_wild.pkl` (v3, used by the app) and `best_v2_model.pkl` (v2)
- `training/`: `train_with_wild.py` (how v3 was trained) and
  `evaluate_wild.py` (how v2 and v3 were scored on wild photos). Both need
  the wild photo dataset, which is not included
- `results/comparison_v2_v3.csv`: the v2 and v3 comparison above

(An earlier version of this list named `models/` and `figures/` folders; they
were never added to the repository.)

## Suggested next steps
1. Expand the dataset — more diseased examples across varied lesion presentations
   and collection contexts. Still likely the single highest-leverage next step.
   For v3 in particular: more wild photos of diseased fish, and a fresh set of
   labelled wild photos kept aside to set the app's cut-offs properly
2. Add a species check (brown, black and yellow bullhead, channel catfish)
   before the melanoma model, since photos online are often of other species
3. Retrain v3 from ImageNet weights, with the lab photos date-balanced as in
   the earlier rounds, and compare
4. Re-train the original (pre-cropping) model and complete the originally-planned
   ensemble comparison (original + cropped), not just the two cropped variants
5. Run the v1+v2 ensemble through full 5-fold cross-validation to confirm the
   95.8% single-split result holds as a real, stable effect
6. Consider ensembling with a second architecture (e.g. resnet18) for further diversity
7. Investigate a hybrid approach — full image plus a fish mask as an additional
   input channel, rather than hard cropping — to preserve potentially useful
   context (body shape, size) while still discouraging background reliance
