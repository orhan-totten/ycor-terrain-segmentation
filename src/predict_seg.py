"""Score saved segmentation runs at full resolution.

python -m src.predict_seg --run seg_mnv2_tl_s42 --split val --save-probs
TEST is guarded by --final-test. Probability caches retain all nine classes.
"""

import os

os.environ["KERAS_BACKEND"] = "torch"

import argparse
import json
import re
from pathlib import Path

import cv2
import keras
import numpy as np
import yaml
from tqdm import tqdm

from . import seg_model  # Register EncoderPreprocessing before loading .keras.
from .config import CACHE_DIR, RESULTS_DIR, SEED, set_seed
from .data import load_full_label
from .evaluate import bootstrap_miou, confusion_matrix, metrics_from_confusion
from .seg_data import SegDataset


CHECKPOINT_DIR = Path(r"C:\ml\me52042\checkpoints")


def validate_run_name(run):
    """Keep run identifiers within their output/checkpoint directories."""
    if not isinstance(run, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run):
        raise ValueError("Run name must contain only letters, digits, dots, _ or -")
    return run


def half_logits(model, x):
    """Infer without gradients, then discard the 16 bottom padding rows."""
    logits = np.asarray(model.predict_on_batch(x), dtype=np.float32)
    if logits.shape != (len(x), 288, 512, 9):
        raise ValueError(f"Unexpected logits shape: {logits.shape}")
    return logits[:, :272]


def softmax(logits):
    """Softmax in float32 before optional float16 cache storage."""
    values = logits - logits.max(axis=-1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=-1, keepdims=True)


def predict_run(run, split="val", *, save_probs=False, final_test=False):
    """Load the best checkpoint, score it, save metrics and return the dict.

    Shared entry point for train_seg's final VAL evaluation. Bilinear resize
    acts on float32 probabilities, before selecting classes 1..8 (never void).
    """
    validate_run_name(run)
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if split == "test" and not final_test:
        raise ValueError("Refusing TEST scoring without --final-test")
    run_dir = RESULTS_DIR / "runs" / run
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    seed = int(config.get("seed", SEED))
    set_seed(seed)
    keras.mixed_precision.set_global_policy(
        "mixed_float16" if config.get("mixed_precision", False) else "float32")
    model = keras.models.load_model(CHECKPOINT_DIR / run / "best.keras", compile=False)
    # Batch 1 bounds full-resolution probability memory and preserves iid order.
    dataset = SegDataset(split, batch_size=1, augment=False, seed=seed,
                         final_test=final_test)
    probability_dir = CACHE_DIR / "probs" / run / split
    if save_probs:
        probability_dir.mkdir(parents=True, exist_ok=True)
    matrices = []
    scored_iids = []
    for index in tqdm(range(len(dataset)), desc=f"Score {split}", disable=None):
        x, _, _ = dataset[index]
        probabilities = softmax(half_logits(model, x))[0]
        # TRAIN is shuffled by SegDataset even without augmentation.
        position = int(dataset.order[index])
        iid = dataset.iids[position]
        if save_probs:
            np.save(probability_dir / f"{iid}.npy", probabilities.astype(np.float16))
        full_probabilities = cv2.resize(probabilities, (1024, 544),
                                        interpolation=cv2.INTER_LINEAR)
        prediction = (full_probabilities[..., 1:].argmax(axis=-1) + 1).astype(np.uint8)
        matrices.append(confusion_matrix(load_full_label(iid), prediction))
        scored_iids.append(iid)
    if not matrices:
        raise ValueError(f"The {split} split is empty")
    metrics = metrics_from_confusion(np.sum(matrices, axis=0))
    metrics.update(miou_ci95=bootstrap_miou(matrices, seed=seed), run=run,
                   split=split, seed=seed, resolution=[544, 1024], iids=scored_iids,
                   upsampling="bilinear_probabilities", n_images=len(matrices),
                   # Kept for paired/run-level bootstraps, as in region_eval.
                   per_image_confusions={iid: cm.tolist()
                                         for iid, cm in zip(scored_iids, matrices)})
    (run_dir / f"{split}_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.final_test:
        parser.error("TEST requires --final-test")
    metrics = predict_run(args.run, args.split, save_probs=args.save_probs,
                          final_test=args.final_test)
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
