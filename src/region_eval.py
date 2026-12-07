"""Map region classifications to pixels and score at full resolution."""

import argparse
import json
from unittest.mock import patch

import cv2
import numpy as np
from tqdm import tqdm

from .config import RESULTS_DIR, SEED, set_seed
from .data import load_cache, load_full_label
from .evaluate import bootstrap_miou, confusion_matrix, metrics_from_confusion
from .regions import _validate_region_map, load_region_map, load_split, region_table


def regions_to_pixels(region_map, region_pred):
    """Assign a nonvoid class to every pixel, including filtered regions."""
    region_map, _, area = _validate_region_map(region_map)
    region_pred = np.asarray(region_pred)
    if (region_pred.shape != (len(area),)
            or not np.issubdtype(region_pred.dtype, np.integer)
            or np.any((region_pred < 1) | (region_pred > 8))):
        raise ValueError("Provide one integer class 1..8 for every region")
    return region_pred[region_map].astype(np.uint8)


def _check_iids(iids, final_test):
    iids = list(iids)
    if not iids or len(set(iids)) != len(iids):
        raise ValueError("Provide nonempty, unique image ids")
    split = load_split()
    for iid in iids:
        if iid not in split:
            raise ValueError(f"Image is absent from the frozen split: {iid}")
        if split[iid][0] == "test" and not final_test:
            raise ValueError("Test scoring requires --final-test (final_test=True)")
    return iids


def _score(scheme, iids, predict, seed):
    per_image = []
    for iid in tqdm(iids, desc=f"Score {scheme}", disable=None):
        region_map = load_region_map(scheme, iid)
        half_prediction = regions_to_pixels(region_map, predict(iid, region_map))
        prediction = cv2.resize(half_prediction, (1024, 544), interpolation=cv2.INTER_NEAREST)
        per_image.append(confusion_matrix(load_full_label(iid), prediction))
    metrics = metrics_from_confusion(np.sum(per_image, axis=0))
    metrics["miou_ci95"] = bootstrap_miou(per_image, seed=seed)
    metrics.update(scheme=scheme, n_images=len(iids), iids=iids,
                   bootstrap_seed=seed, per_image_confusions={
                       iid: cm.tolist() for iid, cm in zip(iids, per_image)})
    return metrics


def score_scheme(scheme, iids, predictions, *, final_test=False, seed=SEED):
    """Score per-image region predictions using the shared metric functions."""
    iids = _check_iids(iids, final_test)
    return _score(scheme, iids, lambda iid, region_map: predictions[iid], seed)


def oracle(scheme, iids, *, final_test=False, seed=SEED):
    """Predict half-resolution GT majority, then evaluate full-resolution GT.

    Lowest class wins a tie. An all-void region predicts class 1 to satisfy
    the nonvoid prediction rule; no training-sample filtering is applied.
    """
    iids = _check_iids(iids, final_test)
    cache_iids, _, labels = load_cache()
    indices = {iid: index for index, iid in enumerate(cache_iids)}

    def predict(iid, region_map):
        majority = region_table(region_map, labels[indices[iid]])["majority"]
        return np.where(majority == 0, 1, majority).astype(np.uint8)

    metrics = _score(scheme, iids, predict, seed)
    metrics["prediction_rule"] = "half-resolution nonvoid majority; ties/all-void choose class 1"
    return metrics


def selftest():
    """Exercise the oracle and full-resolution scorer with two mixed regions."""
    region_map = np.zeros((272, 512), dtype=np.int32)
    region_map[:, 256:] = 1
    label = np.ones_like(region_map, dtype=np.uint8)
    label[:, 256:] = 2
    label[:68, :256] = 2
    label[:68, 256:] = 1
    label[0] = 0
    expected_half = np.where(region_map == 0, 1, 2).astype(np.uint8)
    full_label = np.repeat(np.repeat(label, 2, axis=0), 2, axis=1)
    full_prediction = np.repeat(np.repeat(expected_half, 2, axis=0), 2, axis=1)
    expected = metrics_from_confusion(confusion_matrix(full_label, full_prediction))
    module = __name__
    with patch(f"{module}.load_split", return_value={"synthetic": ("train", 0)}), \
         patch(f"{module}.load_cache", return_value=(["synthetic"], None, label[None])), \
         patch(f"{module}.load_region_map", return_value=region_map), \
         patch(f"{module}.load_full_label", return_value=full_label):
        actual = oracle("synthetic", ["synthetic"])
        for key, value in expected.items():
            assert actual[key] == value, key
        assert actual["miou_ci95"] == [expected["miou"], expected["miou"]]
        assert score_scheme("synthetic", ["synthetic"],
                            {"synthetic": np.array([1, 2])})["confusion"] == expected["confusion"]
    table = region_table(np.array([[0, 0], [1, 1]]), np.array([[0, 0], [2, 1]]))
    np.testing.assert_array_equal(table["majority"], [0, 1])
    np.testing.assert_allclose(table["purity"], [0, 0.5])
    np.testing.assert_allclose(table["void_frac"], [1, 0])
    print("Region oracle self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", default="grid32")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--n-images", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.final_test:
        parser.error("--split test requires --final-test")
    if args.n_images is not None and args.n_images < 1:
        parser.error("--n-images must be positive")
    set_seed(args.seed)
    if args.selftest:
        selftest()
        return
    iids = sorted(iid for iid, (name, _) in load_split().items() if name == args.split)
    if args.n_images is not None:
        rng = np.random.default_rng(args.seed)
        iids = sorted(rng.choice(iids, size=min(args.n_images, len(iids)), replace=False).tolist())
    metrics = oracle(args.scheme, iids, final_test=args.final_test, seed=args.seed)
    metrics.update(split=args.split, seed=args.seed)
    output = RESULTS_DIR / "regions" / f"oracle_{args.scheme}_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Oracle mIoU: {metrics['miou']}; saved {output}")


if __name__ == "__main__":
    main()
