"""
Ensembling the original and v2-cropped models
------------------------------------------------
Averages predictions from two models trained on differently-processed
versions of the same underlying data (original full-frame images vs.
SAM-cropped images), on the theory that each may catch cases the other
misses -- a simple way to improve robustness without new data.

Run this in the same Colab session where both learn_final (original) and
learn_v2 (cropped v2) are already loaded/trained.
"""

import numpy as np
import torch


def ensemble_predict(img_array, learn_a, learn_b, weight_a=0.5):
    """Average class probabilities from two fastai Learners for one image.

    img_array: a numpy array (as returned by e.g. np.array(PIL_image))
    weight_a: how much to trust learn_a vs learn_b (0.5 = equal weight)
    """
    _, _, probs_a = learn_a.predict(img_array)
    _, _, probs_b = learn_b.predict(img_array)

    probs_a = probs_a.numpy()
    probs_b = probs_b.numpy()

    combined = weight_a * probs_a + (1 - weight_a) * probs_b
    pred_idx = int(np.argmax(combined))
    pred_class = learn_a.dls.vocab[pred_idx]
    confidence = float(combined[pred_idx])
    return pred_class, pred_idx, confidence, probs_a, probs_b


def evaluate_ensemble_on_validation(learn_a, dls_a, learn_b, weight_a=0.5):
    """
    Compare ensemble accuracy against each individual model on learn_a's
    validation set. Assumes both models' validation sets contain the same
    underlying images (same filenames), which holds here since both were
    built with seed=42 from the same balanced source images.
    """
    from PIL import Image

    items_a = list(dls_a.valid_ds.items)

    correct_a = correct_b = correct_ensemble = 0
    total = 0
    disagreements = []

    for item in items_a:
        fname = item.name
        actual = item.parent.name  # class name from folder
        img_array = np.array(Image.open(item))

        pa_cls, pa_idx, pa_probs = learn_a.predict(img_array)
        pb_cls, pb_idx, pb_probs = learn_b.predict(img_array)

        combined = weight_a * pa_probs.numpy() + (1 - weight_a) * pb_probs.numpy()
        ens_idx = int(np.argmax(combined))
        ens_cls = learn_a.dls.vocab[ens_idx]

        total += 1
        if str(pa_cls) == actual:
            correct_a += 1
        if str(pb_cls) == actual:
            correct_b += 1
        if str(ens_cls) == actual:
            correct_ensemble += 1

        if str(pa_cls) != str(pb_cls):
            disagreements.append((fname, actual, str(pa_cls), str(pb_cls), str(ens_cls)))

    print(f"Model A (original) accuracy:      {correct_a}/{total} = {correct_a/total:.3f}")
    print(f"Model B (v2 cropped) accuracy:     {correct_b}/{total} = {correct_b/total:.3f}")
    print(f"Ensemble accuracy:                 {correct_ensemble}/{total} = {correct_ensemble/total:.3f}")
    print(f"\nDisagreements between the two models: {len(disagreements)}")
    for fname, actual, pa, pb, ens in disagreements:
        print(f"  {fname}: actual={actual}, A said {pa}, B said {pb}, ensemble said {ens}")

    return correct_a / total, correct_b / total, correct_ensemble / total, disagreements


# Example usage (run in Colab, after both learn_final/dls_final and
# learn_v2/dls_v2 exist):
#
# acc_a, acc_b, acc_ens, disagreements = evaluate_ensemble_on_validation(
#     learn_final, dls_final, learn_v2, weight_a=0.5
# )
