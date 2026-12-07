"""NumPy segmentation metrics: rows are ground truth, columns predictions.

Void ground truth is discarded. A void prediction on a labelled pixel remains
an error in a 9x9 matrix. Classes absent from GT and predictions are undefined.
An 8x8 input uses class order 1..8 and cannot represent void predictions.
"""

import numpy as np

from .classes import NON_TRAVERSABLE, TRAVERSABLE


def confusion_matrix(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes must match")
    for values in (target, prediction):
        if not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > 8)):
            raise ValueError("Labels must be integers from 0 to 8")
    keep = target != 0
    return np.bincount(9 * target[keep].astype(np.int64) + prediction[keep],
                       minlength=81).reshape(9, 9)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def json_list(values):
    """Represent undefined (NaN) class scores as JSON null, not nonstandard NaN."""
    return [None if np.isnan(value) else float(value) for value in values]


def defined_mean(values):
    """Avoid an empty-mean warning when no classes are defined."""
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


def metrics_from_confusion(confusion):
    """Compute all metrics; IoU/F1 arrays follow class indices 1..8."""
    cm = np.asarray(confusion, dtype=float).copy()
    if cm.shape == (8, 8):
        cm = np.pad(cm, ((1, 0), (1, 0)))
    if cm.shape != (9, 9) or np.any(cm < 0) or not np.isfinite(cm).all():
        raise ValueError("Expected a finite, nonnegative 9x9 or 8x8 matrix")
    cm[0] = 0  # Ignore void GT even if supplied by another caller.
    support = cm.sum(axis=1)[1:]
    predicted = cm.sum(axis=0)[1:]
    tp = np.diag(cm)[1:]
    union = support + predicted - tp
    iou = divide(tp, union)
    precision = divide(tp, predicted)
    recall = divide(tp, support)
    f1 = divide(2 * tp, support + predicted)
    # An unseen class is undefined; a false-positive-only class still scores zero.
    for values in (iou, precision, recall, f1):
        values[union == 0] = np.nan
    total = cm.sum()
    unsafe = cm[np.ix_(NON_TRAVERSABLE, TRAVERSABLE)].sum()
    unsafe_total = cm[list(NON_TRAVERSABLE)].sum()
    return {"class_ids": list(range(1, 9)), "iou": json_list(iou),
            "miou": defined_mean(iou), "miou_fixed8": float(np.nansum(iou) / 8),
            "fw_iou": float((divide(support, total) * np.nan_to_num(iou)).sum()),
            "pixel_accuracy": float(divide(tp.sum(), total)),
            "pixel_error": float(1 - divide(tp.sum(), total)) if total else None,
            "precision": json_list(precision), "recall": json_list(recall),
            "f1": json_list(f1), "macro_f1": defined_mean(f1),
            "support": support.astype(np.int64).tolist(),
            "row_normalised_confusion": divide(cm, cm.sum(axis=1, keepdims=True)).tolist(),
            "unsafe_traversable_fraction": float(divide(unsafe, unsafe_total)),
            "unsafe_gt_pixels": int(unsafe_total), "confusion": cm.astype(np.int64).tolist()}


def resample_indices(rng, n_images, groups=None):
    """One bootstrap draw of image indices.

    groups=None: resample images with replacement (image-level bootstrap).
    groups given (one run id per image): resample whole runs with replacement
    and take every image of each drawn run (run-level bootstrap). This keeps
    correlated frames of a run together.
    """
    if groups is None:
        return rng.integers(0, n_images, size=n_images)
    groups = np.asarray(groups)
    if groups.shape != (n_images,):
        raise ValueError("Provide one group id per image")
    run_ids = np.unique(groups)
    drawn = rng.choice(run_ids, size=len(run_ids), replace=True)
    return np.concatenate([np.flatnonzero(groups == run) for run in drawn])


def _miou(matrices, indices):
    score = metrics_from_confusion(matrices[indices].sum(axis=0))["miou"]
    return np.nan if score is None else score


def _check(matrices, n_bootstrap):
    matrices = np.asarray(matrices)
    if matrices.ndim != 3 or len(matrices) == 0 or n_bootstrap < 1:
        raise ValueError("Provide nonempty per-image matrices and positive resample count")
    return matrices


def bootstrap_miou(per_image_confusions, n_bootstrap=1000, seed=42, groups=None):
    """Percentile 95% CI by resampling and summing per-image confusion matrices.

    Without groups this resamples images, which ignores within-run dependence;
    pass groups (run id per image) for the run-level CI.
    """
    matrices = _check(per_image_confusions, n_bootstrap)
    rng = np.random.default_rng(seed)
    scores = np.array([_miou(matrices, resample_indices(rng, len(matrices), groups))
                       for _ in range(n_bootstrap)])
    if not np.isfinite(scores).any():
        return [None, None]
    return json_list(np.nanpercentile(scores, [2.5, 97.5]))


def paired_miou_difference(confusions_a, confusions_b, n_bootstrap=2000, seed=42,
                           groups=None):
    """Paired bootstrap of mIoU(A) - mIoU(B) on the same images.

    Both models must be scored on the same images in the same order. Each
    resample draws one set of indices and applies it to BOTH models, so the
    difference is not inflated by which images happened to be drawn.
    If the 95% CI contains 0, the difference is reported as not significant.
    """
    a, b = _check(confusions_a, n_bootstrap), _check(confusions_b, n_bootstrap)
    if a.shape != b.shape:
        raise ValueError("Paired comparison needs the same images for both models")
    everything = np.arange(len(a))
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        indices = resample_indices(rng, len(a), groups)
        differences.append(_miou(a, indices) - _miou(b, indices))
    low, high = np.nanpercentile(differences, [2.5, 97.5])
    return {"difference": float(_miou(a, everything) - _miou(b, everything)),
            "ci95": [float(low), float(high)],
            "significant": bool(low > 0 or high < 0),
            "n_bootstrap": n_bootstrap,
            "unit": "image" if groups is None else "run"}


def sanity_test():
    """Hand-counted checks include void predictions and safety errors."""
    gt = np.array([0, 1, 1, 2, 4, 5, 6, 7, 8])
    pred = np.array([8, 1, 0, 1, 2, 5, 3, 7, 8])
    cm = confusion_matrix(gt, pred)
    result = metrics_from_confusion(cm)
    assert cm.sum() == 8 and cm[0].sum() == 0
    np.testing.assert_allclose(result["iou"], [1/3, 0, 0, 0, 1, 0, 1, 1])
    np.testing.assert_allclose(result["pixel_accuracy"], 0.5)
    np.testing.assert_allclose(result["unsafe_traversable_fraction"], 0.5)
    np.testing.assert_allclose(result["precision"][0], 0.5)
    np.testing.assert_allclose(result["recall"][0], 0.5)
    np.testing.assert_allclose(result["fw_iou"], (2/3 + 3)/8)
    assert metrics_from_confusion(np.eye(8))["miou"] == 1
    perfect = confusion_matrix(np.arange(1, 9), np.arange(1, 9))
    assert bootstrap_miou([perfect, perfect], 20) == [1, 1]
    assert result["iou"][2] == 0  # Class 3 has one false positive, so union = 1.
    absent = metrics_from_confusion(confusion_matrix(np.array([1]), np.array([1])))
    for key in ("iou", "precision", "recall", "f1"):
        assert absent[key][1:] == [None] * 7
    assert absent["miou"] == absent["macro_f1"] == 1
    assert absent["miou_fixed8"] == 1 / 8
    assert bootstrap_miou([np.diag([0, 1, 0, 0, 0, 0, 0, 0, 0])], 20) == [1, 1]
    assert metrics_from_confusion(np.zeros((9, 9)))["miou"] is None
    # Run-level draws keep whole runs: every drawn index set is a union of runs.
    rng = np.random.default_rng(0)
    groups = np.array([0, 0, 0, 1, 1, 2])
    for _ in range(20):
        drawn = resample_indices(rng, 6, groups)
        for run in np.unique(groups[drawn]):
            assert np.count_nonzero(groups[drawn] == run) % np.count_nonzero(groups == run) == 0
    assert bootstrap_miou([perfect, perfect], 20, groups=[0, 1]) == [1, 1]
    # Paired difference: identical models differ by exactly 0 and are not significant.
    wrong = confusion_matrix(np.arange(1, 9), np.roll(np.arange(1, 9), 1))
    same = paired_miou_difference([perfect, wrong], [perfect, wrong], 50)
    assert same["difference"] == 0 and same["ci95"] == [0, 0] and not same["significant"]
    # A model that is perfect on every image beats one that is always wrong.
    better = paired_miou_difference([perfect] * 4, [wrong] * 4, 50, groups=[0, 0, 1, 1])
    assert better["difference"] == 1 and better["significant"] and better["unit"] == "run"
    print("Evaluation sanity tests passed")


if __name__ == "__main__":
    sanity_test()
