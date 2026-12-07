"""The single split_v1 TEST run, as set out in results/test_protocol.md.

Usage, in this order:
    python -m src.test_run --stage classical --final-test
    python -m src.test_run --stage cnn --final-test
    python -m src.test_run --stage compare --final-test

Outputs go to results/test/. Checkpoints are verified by SHA-256 first.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np

from .config import RESULTS_DIR, SEED
from .data import load_cache, load_full_label, pixel_mode
from .evaluate import (bootstrap_miou, confusion_matrix, metrics_from_confusion,
                       paired_miou_difference)
from .regions import load_split

N_BOOTSTRAP = 2000
OUT = RESULTS_DIR / "test"
CHECKPOINTS = Path(r"C:\ml\me52042\checkpoints")

# Classical rule picks (results/test_protocol.md, section 2) and their hashes at protocol time.
CLASSICAL = {
    "grid32_hand": ("grid32", "hand", "16c2d39b558149d45fe1033ac230d8ab5164f9ac48b925970f9ed83b7dac9ed9"),
    "grid32_sam2enc": ("grid32", "sam2enc", "045ba4b0cf58f09faf37abcd6b7b835f1e6642c71472ab7d17c589543dc1bc70"),
    "sam1_hand": ("sam1", "hand", "7847877677d86d2c45887d34b2ca95ec67095eb299edb05b77359239bf0d25a6"),
    "sam1_sam2enc": ("sam1", "sam2enc", "2fd5cd8c21bc10c187f13a091c1bdef13dde86f83607b2ce77bd3b8eb97929bf"),
}
TL_S42_HASH = "d63265b8c8f0be97e03c448fd732d496b13401bf7ce27d89cbc6d49faa787c51"
CNN_RUNS = [f"seg_mnv2_tl_s{s}" for s in (42, 43, 44)] + \
           [f"seg_mnv2_scratch_s{s}" for s in (42, 43, 44)]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_hash(path, expected=None):
    value = sha256(path)
    if expected is not None and value != expected:
        raise RuntimeError(f"Checkpoint changed since the protocol: {path}")
    with open(OUT / "checkpoint_hashes.txt", "a", encoding="utf-8") as stream:
        stream.write(f"{value}  {path}\n")


def iids_of(split):
    return sorted(iid for iid, (name, _) in load_split().items() if name == split)


def save(name, split, metrics):
    """One JSON per model and split; per-image confusions are kept."""
    metrics = {k: v for k, v in metrics.items() if k != "miou_ci95"}  # 1,000-draw CI
    (OUT / f"{name}_{split}.json").write_text(json.dumps(metrics, indent=2) + "\n")


def stage_classical():
    from .classical import load_features
    from .region_eval import score_scheme
    # Mode baseline: TRAIN per-pixel mode, as in src/baseline_mode.py.
    cache_iids, _, labels = load_cache()
    index = {iid: n for n, iid in enumerate(cache_iids)}
    mode = pixel_mode(labels, [index[i] for i in iids_of("train")])
    mode = cv2.resize(mode, (1024, 544), interpolation=cv2.INTER_NEAREST)
    for split in ("test", "train"):
        per_image = {i: confusion_matrix(load_full_label(i), mode) for i in iids_of(split)}
        metrics = metrics_from_confusion(np.sum(list(per_image.values()), axis=0))
        metrics["per_image_confusions"] = {i: m.tolist() for i, m in per_image.items()}
        save("mode_baseline", split, metrics)
        print("mode_baseline", split, metrics["miou"], flush=True)
    # Classical rule picks, scored from their saved checkpoints (no refit).
    for name, (scheme, featset, expected) in CLASSICAL.items():
        path = CHECKPOINTS / "classical" / f"{name}.joblib"
        record_hash(path, expected)
        model = joblib.load(path)
        data, _ = load_features(scheme, featset)
        for split in ("test", "train"):
            predictions = {}
            for iid in iids_of(split):
                rows = np.flatnonzero(data["iid"] == iid)
                rows = rows[np.argsort(data["region_id"][rows])]
                predictions[iid] = model.predict(data["X"][rows]).astype(np.uint8)
            metrics = score_scheme(scheme, iids_of(split), predictions,
                                   final_test=(split == "test"), seed=SEED)
            save(name, split, metrics)
            print(name, split, metrics["miou"], flush=True)


def stage_cnn():
    from .predict_seg import predict_run
    for run in CNN_RUNS:
        state = RESULTS_DIR / "runs" / run / "state.json"
        if not state.exists() or not json.loads(state.read_text())["finished"]:
            print("Skipping (training not finished):", run, flush=True)
            continue
        record_hash(CHECKPOINTS / run / "best.keras",
                    TL_S42_HASH if run == "seg_mnv2_tl_s42" else None)
        for split in ("test", "train"):
            # Cache test probabilities for the cost-map and uncertainty figures.
            metrics = predict_run(run, split, save_probs=(split == "test"),
                                  final_test=(split == "test"))
            save(run, split, metrics)
            print(run, split, metrics["miou"], flush=True)


def load(name, split):
    return json.loads((OUT / f"{name}_{split}.json").read_text())


def matrices(metrics, iids):
    return np.array([metrics["per_image_confusions"][i] for i in iids])


def median_seed(prefix):
    """Test protocol section 3: the seed whose full-res VAL mIoU is the median of those run."""
    scores = {}
    for seed in (42, 43, 44):
        path = RESULTS_DIR / "runs" / f"{prefix}_s{seed}" / "val_metrics.json"
        if (OUT / f"{prefix}_s{seed}_test.json").exists():
            scores[seed] = json.loads(path.read_text())["miou"]
    ordered = sorted(scores, key=scores.get)
    return f"{prefix}_s{ordered[(len(ordered) - 1) // 2]}", scores


def stage_compare():
    test_iids = iids_of("test")
    split = load_split()
    runs = np.array([split[i][1] for i in test_iids])
    models = ["mode_baseline", *CLASSICAL,
              *[r for r in CNN_RUNS if (OUT / f"{r}_test.json").exists()]]
    rows, per_model = [], {}
    for name in models:
        test = load(name, "test")
        per_model[name] = matrices(test, test_iids)
        val_path = (RESULTS_DIR / "runs" / name / "val_metrics.json" if name.startswith("seg_")
                    else RESULTS_DIR / "classical" / name / "val_metrics_best.json")
        val = (json.loads((RESULTS_DIR / "baselines_val.json").read_text())["pixel_mode"]
               if name == "mode_baseline" else json.loads(val_path.read_text()))
        rows.append({
            "model": name, "test_miou": test["miou"], "test_miou_fixed8": test["miou_fixed8"],
            "test_ci95_image": bootstrap_miou(per_model[name], N_BOOTSTRAP, SEED),
            "test_ci95_run": bootstrap_miou(per_model[name], N_BOOTSTRAP, SEED, groups=runs),
            "test_macro_f1": test["macro_f1"], "test_pixel_accuracy": test["pixel_accuracy"],
            "test_unsafe_fraction": test["unsafe_traversable_fraction"],
            **{f"test_iou_{c}": v for c, v in zip(range(1, 9), test["iou"])},
            "train_miou": load(name, "train")["miou"], "val_miou": val["miou"]})
        print(rows[-1]["model"], rows[-1]["test_miou"], flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tl, tl_scores = median_seed("seg_mnv2_tl")
    scratch, scratch_scores = median_seed("seg_mnv2_scratch")
    pairs = [("sam1_sam2enc", tl), ("grid32_sam2enc", "grid32_hand"),
             ("sam1_sam2enc", "sam1_hand")]
    paired = {f"{a} - {b}": {unit: paired_miou_difference(
                  per_model[a], per_model[b], N_BOOTSTRAP, SEED,
                  groups=None if unit == "image" else runs)
              for unit in ("image", "run")} for a, b in pairs}
    (OUT / "paired_differences.json").write_text(json.dumps(paired, indent=2) + "\n")

    # Test protocol section 8: 10th/50th/90th percentile of per-image mIoU, median TL seed;
    # nearest rank, ties broken by lower iid.
    per_image = []
    for iid, cm in zip(test_iids, per_model[tl]):
        score = metrics_from_confusion(cm)["miou"]
        per_image.append((score, iid))
    per_image.sort()
    picks = {p: per_image[int(np.ceil(p / 100 * len(per_image))) - 1] for p in (10, 50, 90)}
    choices = {"median_tl_run": tl, "tl_val_miou": tl_scores,
               "median_scratch_run": scratch, "scratch_val_miou": scratch_scores,
               "cost_map_images": {str(p): {"iid": iid, "per_image_miou": s}
                                   for p, (s, iid) in picks.items()}}
    (OUT / "selections.json").write_text(json.dumps(choices, indent=2) + "\n")
    print(json.dumps(paired, indent=2), json.dumps(choices, indent=2), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("classical", "cnn", "compare"))
    parser.add_argument("--final-test", action="store_true",
                        help="Required: scores the split_v1 TEST set")
    args = parser.parse_args()
    if not args.final_test:
        raise SystemExit("Refusing to score TEST without --final-test.")
    OUT.mkdir(parents=True, exist_ok=True)
    {"classical": stage_classical, "cnn": stage_cnn, "compare": stage_compare}[args.stage]()


if __name__ == "__main__":
    main()
