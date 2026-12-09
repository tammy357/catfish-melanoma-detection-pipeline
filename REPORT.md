# Catfish Melanoma Detection — Analysis Report

## Overview
An image classifier for detecting transmissible melanoma in brown bullhead catfish
from photographs, built as a lightweight field-identification aid. This report
documents the full pipeline: data preparation, a significant confound discovered
and corrected mid-project, model performance, interpretability analysis, external
validation, two rounds of a fish-cropping improvement, an ensembling experiment,
retraining on wild photos (v3), a species check and an iNaturalist scanner
(round 4), and the deployed demo application.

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

**A correction to how v3's testing was described.** The README and the app
said v3 had only been tested on brown bullheads. Of its 38 wild test photos of
diseased fish, 14 were stated to be brown bullheads, 5 yellow and 2 black, and
for 17 the species was not given or uncertain, so "tested on bullheads, mostly
brown bullheads" is accurate. It has not been tested on channel catfish,
burbot or madtoms.

## Improvement round 4: a species check and an iNaturalist scanner

**Why.** Surveys of photos posted online (iNaturalist, Fishbrain, reports sent
to researchers) meet fish whose species is missing or wrong: the three
bullheads are easy to confuse, and some "bullheads" are channel catfish.
Melanoma may also occur in other catfish, and channel catfish, burbot and
brindled madtoms have natural spots or mottling that a melanoma model could
mistake for disease. So each result should say which species the photo most
likely shows, and the app should be able to scan iNaturalist directly.

**Data.** Research-grade iNaturalist observations of the six species with a
photo under CC0, CC BY or CC BY-NC (the same three licences as v3's
iNaturalist photos), the first such photo of each observation, at most five
observations per observer, up to 500 per species drawn at random from all of
them (`training/fetch_species_photos.py`, December 2026):

| Species | Observations available | Photos used | Observers |
|---|---|---|---|
| Brown bullhead | 3,604 | 499 | 426 |
| Black bullhead | 2,728 | 500 | 415 |
| Yellow bullhead | 3,032 | 500 | 395 |
| Channel catfish | 8,557 | 500 | 427 |
| Burbot | 871 | 500 | 365 |
| Brindled madtom | 427 | 305 | 172 |

That is 2,804 photos from 1,918 observers (2,517 CC BY-NC, 239 CC BY, 48 CC0),
taken between 1969 and 2026, four in five of them from 2021 on. Six
observations were left out because the same person posted them on the same day
as one of the wild photo set's records, so that the check on those photos
below is independent.
Observers were split at random, 80% for training and 20% for testing; anyone
whose photos v3 had seen stayed on the training side. The test side holds 492
photos from 347 observers (53 to 98 per species).

**Training.** resnet34 with fastai 2.7.19, starting from v3's weights (ImageNet
weights could not be downloaded here), 224-pixel images, the same augmentation
as before, one epoch with the body frozen and then eight more. Photos are
padded to a square rather than cropped, so the tail, fins and chin barbels
(the features that tell these species apart) stay in view. Each model took
40 to 50 minutes of training on two CPU cores. The machine used restarted
twice during training. The first restart stopped the first model, which was
trained again from the start. The second stopped the second model; carrying on
from its checkpoint replayed the batches and augmentations it had just seen,
which made it overfit, so that attempt was dropped and the model trained again
from the start. The script now saves a checkpoint after every epoch and, when
it carries on after a stop, draws fresh batches.

**First model: good on iNaturalist photos, wrong on diseased fish.** Trained on
the iNaturalist photos alone, scored the way the app scores (four views
averaged), on the 492 test photos:

- the most likely species was right for 344 (70%): 87% of madtoms, 77% of
  burbot, 72% of channel catfish, 68% of black bullheads, 65% of yellow
  bullheads and only 54% of brown bullheads;
- the broad group (bullhead, channel catfish, burbot or madtom) was right for
  419 (85%), and 232 of 248 bullheads (94%) were called bullheads.

On the wild photo set, though, it put 39 of 117 diseased fish (33%) outside the
bullheads: 20 as channel catfish, 15 as burbot and 4 as madtoms. Looking at
them showed nearly all to be bullheads with heavy melanoma: the model, which
had only seen healthy fish, read the black blotches as the natural markings of
the spotted species, often with 90% confidence or more. It did the same with
35% of the lab photos of brown bullheads. A species check like that would hide
the cases that matter most, so it was not used.

**Second model: with diseased bullheads added.** The same training, with 142
photos added to the training side only: the wild photos of diseased fish on v3's
training side whose species the source stated (40 brown, 3 black, 1 yellow
bullhead), and the lab photos screenshotted on 8 July (98, all brown
bullheads, copies of wild or iNaturalist photos left out). It is tested on
the same 492 iNaturalist photos, on the other wild photos, and on the lab photos
screenshotted on 9 July.

**Results.** Both models scored the way the app scores (four views
averaged), on the same photos:

| | Model 1 (iNaturalist only) | Model 2 (diseased bullheads added; in the app) |
|---|---|---|
| iNaturalist test photos (492): most likely species right | 344 (70%) | 329 (67%) |
| iNaturalist test photos: broad group right | 419 (85%) | 411 (84%) |
| Wild photos of diseased fish not used in training (73): put outside the bullheads | 29 | 11 |
| the same 73: given the "looks like another species" note (rules below) | 7 | 1 |
| Lab photos of 9 July (75 brown bullheads): put outside the bullheads | 24 | 19 |
| the same 75: given the note | 7 | 5 |

Model 2 gives up a little on iNaturalist photos, which are nearly all of
healthy fish, to stop mistaking diseased bullheads for other species, so it is
the one in the app.

**What the app shows.** The broad group comes first. If the three bullheads
together are at least 60% likely, the answer is a bullhead: named as brown,
black or yellow if that species alone is at least 80% likely, and otherwise
"Bullhead, species unclear" with the three shares. Channel catfish, burbot or
a madtom is named only from 90%, with a note that the species has natural
spots or mottling, that the melanoma model was tested on bullheads only, and
that melanoma can make a bullhead look like it. Anything else is "species
unclear" with the two likeliest answers. On the iNaturalist test photos:

| True species | Photos | Named right | Named wrong | "Bullhead, species unclear" | "Species unclear" | With the other-species note |
|---|---|---|---|---|---|---|
| Brown bullhead | 83 | 17 | 10 | 45 | 11 | 4 |
| Black bullhead | 81 | 29 | 2 | 41 | 9 | 0 |
| Yellow bullhead | 84 | 25 | 6 | 43 | 10 | 1 |
| Channel catfish | 98 | 48 | 3 | 12 | 35 | 48 |
| Burbot | 93 | 50 | 7 | 3 | 33 | 53 |
| Brindled madtom | 53 | 33 | 3 | 4 | 13 | 34 |

So a bullhead species, when named, was right 71 times in 93; 5 of the 248
bullheads got the other-species note; and channel catfish, burbot and madtoms
were named, with the note, about half the time, and otherwise were mostly
"species unclear". On the 73 wild photos of diseased fish not used in training, the app
said brown bullhead for 31, yellow or black bullhead for 3, "bullhead, species
unclear" for 24 and "species unclear" for 14, and gave the note to one (called
a channel catfish). On the other 86 wild photos it gave the note to one. On the
lab photos of 9 July (all brown bullheads, photographed in a way unlike
anything in the iNaturalist set) it said brown bullhead for 19, black for 7,
"bullhead, species unclear" for 28, "species unclear" for 16, and gave the note
to 5. The counts per species are in `results/species_check_test.csv`.

**What this shows.**
- The check is fairly reliable for the broad group on photos like
  iNaturalist's, and much less so for which bullhead, so the app leads with
  the group and names a bullhead species only when the model is sure.
- A species model trained on photos of healthy fish alone is not safe for
  this use: it would have labelled the most advanced cases as other species.
  Photos of diseased bullheads fixed most of that, but nearly all of them were
  brown bullheads; diseased black and yellow bullheads are still barely
  represented.
- The cut-offs (60%, 80% and 90%) were chosen from these same test photos, so
  they are provisional and should be checked on new photos.

**The iNaturalist scanner.** `app/scan_inaturalist.py` looks up the taxa and
place by name, pulls observations from the date range (newest first,
research-grade and needs-ID by default), downloads up to three openly
licensed photos of each, checks every photo with both models, keeps each
observation's highest melanoma score, and writes a ranked CSV and a review
page with thumbnails, links and photo credits. It pauses between requests and
retries a broken transfer. Besides the tests with a pretend iNaturalist, it
was run against iNaturalist itself on five recent New Brunswick observations:
it took 30 seconds and flagged one as likely, which has been passed on for
review. Fishing apps such as Fishbrain are not reached by the scanner; photos
saved from them can be checked with `triage_folder.py`.

## Round 5: channel catfish, burbot and madtoms

The question: can the melanoma score be trusted on channel catfish, burbot
and madtoms, which may also get the disease?

**No confirmed cases to test on.** The transmissible melanoma has so far been
described only in brown bullheads: in Lake Memphremagog (Vermont and Quebec),
where the genome study sampled brown bullheads only
([Curd et al. 2026](https://doi.org/10.1038/s41586-026-10828-6)), and as
melanistic lesions in brown bullheads from Hermon Pond (Maine) and Village
Pond (New Hampshire) as well
([Blazer et al. 2026](https://doi.org/10.1111/jfd.70207)). A search of PubMed
and the web found no reported melanoma in channel catfish or burbot, and the
iNaturalist searches of December 2026 found no likely case in either species.
So whether the model detects melanoma in these species can't be measured yet.

**Alerts on presumed-healthy fish.** Every openly licensed photo downloaded
for the species check was scored the way the app scores it (four views).
None of them was used to train the melanoma model; 185 were left out because
they were in the labelled iNaturalist set or might show disease.

| Species | Photos | "Likely" (0.5 and above) | "Possible" (0.25 to 0.5) | Any alert (95% interval) |
|---|---|---|---|---|
| Brown bullhead | 451 | 32 (7%) | 33 | 65 (14%; 12–18%) |
| Black bullhead | 499 | 46 (9%) | 41 | 87 (17%; 14–21%) |
| Yellow bullhead | 500 | 22 (4%) | 17 | 39 (8%; 6–11%) |
| Channel catfish | 500 | 65 (13%) | 52 | 117 (23%; 20–27%) |
| Burbot | 500 | 27 (5%) | 40 | 67 (13%; 11–17%) |
| Brindled madtom | 305 | 13 (4%) | 7 | 20 (7%; 4–10%) |

These are random iNaturalist photos, not examined fish, so for the bullheads
a few of the alerts may be real cases. The 92 channel catfish and burbot
photos scored "likely" were checked by eye, and none showed melanoma-like
lesions: many were dead fish, distant shots of an angler holding a catch, or
fish with their natural spots. On channel catfish the app raises an alert on
about one photo in four, more often than on brown bullheads.

**The species note.** Before this round, the note went on only about half
of the held-out channel catfish, burbot and madtoms, because those species
are named only from 90%; of 29 alerts on held-out channel catfish, 17 came
without the note. "Species unclear" answers now get a note as well, since one
of their two answers is always one of these species. On the held-out photos
of the species check:

| True species | Photos | With the note, before | After | Alerts | Alerts with the note, before | After |
|---|---|---|---|---|---|---|
| Channel catfish | 98 | 48 | 83 | 29 | 12 | 23 |
| Burbot | 93 | 53 | 86 | 10 | 5 | 8 |
| Brindled madtom | 53 | 34 | 47 | 4 | 2 | 4 |
| Brown bullhead | 83 | 4 | 15 | 9 | 0 | 2 |
| Black bullhead | 81 | 0 | 9 | 13 | 0 | 0 |
| Yellow bullhead | 84 | 1 | 11 | 6 | 0 | 1 |

The cost: 15 of the 80 photos of diseased fish in the wild set get a
"species unclear" answer, so they now carry the note too (before, 1 did).
The note says that melanoma's dark patches can make a bullhead look spotted
and asks for the species to be checked, and the score and tier are unchanged.
Channel catfish that the species check calls a bullhead (15 of 98) still get
no note: catching those would mean naming more diseased bullheads as other
species.

The alert cut-offs were not changed. A stricter cut-off for channel catfish
would cut false alarms, but with no confirmed cases there is no way to know
what it would miss.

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
5. **Species check** (round 4): each result also names the most likely of six
   species, or says "bullhead, species unclear" or "species unclear", with a
   note when the fish may not be a brown bullhead. It never hides a photo, and
   the batch CSV and `triage_folder.py` get the same columns.
6. **iNaturalist scanner** (round 4): `app/scan_inaturalist.py` checks recent
   observations from a place and date range and writes a ranked CSV and a
   review page with links and photo credits.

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
- The melanoma model was tested on bullheads only, mostly brown bullheads.
  Whether it detects melanoma in channel catfish, burbot or madtoms is
  untested, as no confirmed cases are known. On presumed-healthy photos it
  raises an alert on 23% of channel catfish, 13% of burbot and 7% of madtoms
  (round 5)
- The species check tells the broad groups (bullhead, channel catfish, burbot,
  madtom) apart much better than brown, black and yellow bullhead, so its
  species answers within the bullheads are a hint. It learned mostly from
  photos of healthy fish, and melanoma's dark patches can still make a
  bullhead look like a spotted species. Its cut-offs were read from its own
  test photos, so they are provisional
- A photo of a fish outside the six species is still given one of the six
  answers (or "species unclear")
- The scanner reaches iNaturalist only; photos from Fishbrain or other apps
  have to be saved into a folder and checked with `triage_folder.py`

## Files in this repository
- `catfish_melanoma_pipeline.ipynb`: full pipeline for the lab models: data
  prep, confound discovery and correction, training, cross-validation,
  Grad-CAM, external validation, SAM cropping (v1 and v2), and
  cross-validation for each stage
- `ensemble_eval.py`: standalone script to ensemble two trained models and
  compare accuracy against each individually
- `app/`: the Flask demo application. `app.py` (web app with single-photo and
  batch checks), `classifier.py` (model loading, four-view scoring, the
  groups and the species check's wording), `triage_folder.py` (the batch
  check for a folder), `scan_inaturalist.py` (the iNaturalist scanner),
  `best_v3_wild.pkl` (v3, used by the app), `best_species.pkl` (the species
  check) and `best_v2_model.pkl` (v2)
- `training/`: `train_with_wild.py` (how v3 was trained) and
  `evaluate_wild.py` (how v2 and v3 were scored on wild photos), which need
  the wild photo dataset (not included); `fetch_species_photos.py`,
  `train_species.py` and `evaluate_species.py` (how the species check was
  made and tested; the first downloads its photos from iNaturalist)
- `tests/test_tools.py`: quick checks that the app and tools run
- `results/comparison_v2_v3.csv`: the v2 and v3 comparison above
- `results/species_check_test.csv`: the species check's results on held-out
  observers (round 4)
- `results/other_species_false_alarms.csv`: alerts on presumed-healthy photos
  of each of the six species (round 5)

(An earlier version of this list named `models/` and `figures/` folders; they
were never added to the repository.)

## Suggested next steps
1. Expand the dataset — more diseased examples across varied lesion presentations
   and collection contexts. Still likely the single highest-leverage next step.
   For v3 in particular: more wild photos of diseased fish, and a fresh set of
   labelled wild photos kept aside to set the app's cut-offs properly
2. Give the species check more photos of diseased fish whose species is known
   (bullheads of all three species, and channel catfish or burbot if cases
   turn up), try larger images for the fine features that separate the
   bullheads, and add an "other fish" class for fish outside the six
3. Test the melanoma model on confirmed cases in species other than bullheads,
   if any are found (the iNaturalist scanner searches channel catfish and
   burbot by default, so a confirmed find there can become the first test
   photo)
4. Run the iNaturalist scanner regularly for the regions being surveyed, and
   keep a list of the candidates it finds and what review made of them
5. Retrain v3 from ImageNet weights, with the lab photos date-balanced as in
   the earlier rounds, and compare
6. Re-train the original (pre-cropping) model and complete the originally-planned
   ensemble comparison (original + cropped), not just the two cropped variants
7. Run the v1+v2 ensemble through full 5-fold cross-validation to confirm the
   95.8% single-split result holds as a real, stable effect
8. Consider ensembling with a second architecture (e.g. resnet18) for further diversity
9. Investigate a hybrid approach — full image plus a fish mask as an additional
   input channel, rather than hard cropping — to preserve potentially useful
   context (body shape, size) while still discouraging background reliance
