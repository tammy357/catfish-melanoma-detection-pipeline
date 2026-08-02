# Catfish Melanoma Detection — Analysis Report

## Overview
An image classifier for detecting transmissible melanoma in brown bullhead catfish
from photographs, built as a lightweight field-identification aid. This report
documents the full pipeline: data preparation, a significant confound discovered
and corrected mid-project, model performance, interpretability analysis, external
validation, two rounds of a fish-cropping improvement, an ensembling experiment,
and the deployed demo application.

## Dataset
- 200 images total: 110 diseased / 90 healthy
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

## Deployed demo application

A demo app was built (Flask, plain HTML — chosen after a Gradio-based version
hit several confirmed upstream bugs across multiple Gradio releases when
deployed on Hugging Face Spaces) with three practical additions on top of the
base model:

1. **Uncertainty band**: predictions below 65% confidence are flagged as
   low-confidence and recommended for manual review, rather than stated as
   fact — directly operationalizing the finding above that low-confidence
   predictions correlate with errors.
2. **Test-time augmentation (TTA)**: each uploaded image is evaluated across
   4 views (original, horizontal flip, ±10° rotation) and predictions are
   averaged, improving robustness to the framing/orientation of new photos.
3. **Basic out-of-distribution guard**: if even the best TTA-averaged
   confidence is below 55%, the app reports "Unclear result" rather than
   forcing a Diseased/Healthy call — intended to catch photos that may not
   clearly show a catfish at all.

The app also displays the Grad-CAM heatmap for every prediction, so a user can
visually check whether the model's attention looks like it's on the fish
before trusting the result.

## Summary table

| Stage | Accuracy (5-fold CV, mean ± std) | Off-fish attention |
|---|---|---|
| Raw dataset (confounded) | ~75–80% (single split, not cross-validated) | not checked |
| Balanced dataset (pre-cropping) | **81.4% ± 6.0%** | 3/12 (25%) |
| Cropped v1 (cleaned) | 77.5% ± 9.2% | 0/12 |
| **Cropped v2 (multi-point + automated QA)** | **76.6% ± 2.8%** | not re-audited visually, but error confidences trend lower/more uncertain |
| Ensemble (v1 + v2) | 95.8% (single split, n=24, not cross-validated) | n/a |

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

## Files in this repository
- `catfish_melanoma_pipeline.ipynb` — full pipeline: data prep, confound
  discovery and correction, training, cross-validation, Grad-CAM, external
  validation, SAM cropping (v1 and v2), and cross-validation for each stage
- `ensemble_eval.py` — standalone script to ensemble two trained models and
  compare accuracy against each individually
- `models/best_cleaned_model.pth` — v1 (cleaned) cropped model checkpoint
- `models/best_v2_model.pth` — v2 (multi-point + automated QA) cropped model checkpoint, the current best-recommended single model given its stability
- `figures/` — confusion matrices, misclassification grids, date-confound
  investigation plots, Grad-CAM overlays
- `app/` — deployed Flask demo application (model inference, Grad-CAM display,
  uncertainty band, TTA, out-of-distribution guard)

## Suggested next steps
1. Expand the dataset — more diseased examples across varied lesion presentations
   and collection contexts. Still likely the single highest-leverage next step.
2. Re-train the original (pre-cropping) model and complete the originally-planned
   ensemble comparison (original + cropped), not just the two cropped variants
3. Run the v1+v2 ensemble through full 5-fold cross-validation to confirm the
   95.8% single-split result holds as a real, stable effect
4. Consider ensembling with a second architecture (e.g. resnet18) for further diversity
5. Investigate a hybrid approach — full image plus a fish mask as an additional
   input channel, rather than hard cropping — to preserve potentially useful
   context (body shape, size) while still discouraging background reliance
