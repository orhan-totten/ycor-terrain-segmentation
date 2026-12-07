"""Void-free spatial mode baseline and the accuracy-vs-mIoU check; VAL only."""

import json
import cv2
import numpy as np
from tqdm import tqdm

from .config import RESULTS_DIR, SEED, SPLITS_DIR, ensure_output_dirs
from .data import load_cache, load_full_label, pixel_mode
from .evaluate import bootstrap_miou, confusion_matrix, metrics_from_confusion
from .split import validate_split


def main():
    ensure_output_dirs()
    iids, _, labels = load_cache()
    split = json.loads((SPLITS_DIR / "split_v1.json").read_text())
    validate_split(split, iids)
    index = {iid: n for n, iid in enumerate(iids)}
    train_indices = [index[iid] for iid in split["splits"]["train"]["iids"]]
    mode = pixel_mode(labels, train_indices)
    # Upsample class indices rather than interpolating labels.
    prediction = cv2.resize(mode, (1024, 544), interpolation=cv2.INTER_NEAREST)
    predictions = {"pixel_mode": prediction,
                   "always_high_vegetation": np.full((544, 1024), 7, dtype=np.uint8)}
    per_image = {name: [] for name in predictions}
    for iid in tqdm(split["splits"]["val"]["iids"], desc="Baselines: VAL only", disable=None):
        target = load_full_label(iid)
        for name, predicted in predictions.items():
            per_image[name].append(confusion_matrix(target, predicted))
    results = {}
    for name, matrices in per_image.items():
        metrics = metrics_from_confusion(np.sum(matrices, axis=0))
        metrics.update({"split": "val", "train_images": len(train_indices) if name == "pixel_mode" else 0,
                    "val_images": len(matrices), "seed": SEED,
                    "prediction": ("train-only half-resolution mode over classes 1-8; nearest-neighbour upsample"
                                   if name == "pixel_mode" else "constant class 7 (high vegetation); no fitting"),
                    "void_policy": "GT void ignored; predictions restricted to classes 1-8; no predicted void",
                    "miou_bootstrap_95_ci": bootstrap_miou(matrices, 1000, SEED),
                    "bootstrap_resamples": 1000,
                    "bootstrap_unit": "image (within-run dependence not modelled)",
                    "metric_policy": "mIoU/macro-F1 average defined classes; miou_fixed8 uses all eight"})
        if name == "pixel_mode":
            metrics.update({"paper_pixel_error": 0.51,
                            "paper_comparison": "Different split and resolution protocol; value reported by Maturana et al. (2018)"})
        results[name] = metrics
        print(f"{name}: VAL pixel error={metrics['pixel_error']:.6f}; "
              f"mIoU={metrics['miou']:.6f}; image-bootstrap CI={metrics['miou_bootstrap_95_ci']}")
    path = RESULTS_DIR / "baselines_val.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved both baselines to {path}; paper mode pixel error reference=0.51")


if __name__ == "__main__":
    main()
