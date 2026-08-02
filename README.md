# Catfish Melanoma Detection Pipeline

Image classifier for detecting transmissible melanoma in brown bullhead catfish,
built as an assistive tool for field/photo-based identification.

## Contents
- `notebooks/` — full Colab notebook: data prep, training, cross-validation, Grad-CAM analysis
- `models/` — best trained model checkpoint (resnet34, fastai)
- `figures/` — confusion matrix, misclassification analysis, Grad-CAM visualizations

## Summary
- Dataset: ~200 images (110 diseased / 90 healthy), later balanced to 124 images
  after identifying and correcting a collection-date confound (see notebook for details)
- Final cross-validated accuracy: 81.4% ± 6.0% (5-fold)
- Grad-CAM analysis: model correctly attends to fish pigmentation in ~75% of cases;
  most errors trace to attention drifting to handling context (gloves/hands) or background
- External validation on 3 out-of-distribution images: 2/3 correct, consistent with the
  above attention pattern

## Known limitations
- Small dataset (~124 balanced images)
- Some residual reliance on photographic context in a subset of predictions
- Recommend fish-region cropping/segmentation as a preprocessing step for future improvement
