"""Run-grouped 5-fold consistency check for the classical pipelines.

Usage: python -m src.kfold_consistency --protocol-approved

Secondary analysis; the split_v1 test result remains the main result. Uses all
1,076 images, so it was run only after results/test_protocol.md was committed.
Whole runs are assigned to five folds (seed 42); each fold is tested once with
three folds for training. Hyperparameters are fixed from split_v1.
"""

import argparse
import json

import numpy as np

from .classical import (capped_indices, estimators, load_features, make_pipeline,
                        write_csv)
from .config import RESULTS_DIR
from .leakage_check import CONFIG, PIPELINES
from .region_eval import score_scheme
from .regions import load_split
from .split import full_pixel_counts

K = 5
SEED = 42
TRIALS = 200_000
MIN_PUDDLE_IMAGES, MIN_OBSTACLE_IMAGES = 1, 10  # classes 4 and 5

# Rule-chosen grid32 + hand classifier (MLP, no reweighting), from its summary.json.
SPECS = {
    "grid32_hand_mlp": dict(scheme="grid32", featset="hand", clf="mlp",
                            params={"clf__alpha": 0.001,
                                    "clf__hidden_layer_sizes": (128, 64)},
                            cap=5000),
    "grid32_hand_rf": PIPELINES["grid32_hand_rf"],              # reference only
    "sam1_sam2enc_svc_balanced": PIPELINES["sam1_sam2enc_svc_balanced"],
}


def assign_folds():
    """Random search over whole-run fold assignments (same idea as split.py)."""
    frozen = load_split()
    run_ids = sorted({run for _, run in frozen.values()})
    iids = sorted(frozen)
    counts = full_pixel_counts(iids)
    run_of = np.array([frozen[iid][1] for iid in iids])
    sizes = np.array([np.count_nonzero(run_of == r) for r in run_ids])
    puddle = np.array([np.count_nonzero((run_of == r) & (counts[:, 4] > 0)) for r in run_ids])
    obstacle = np.array([np.count_nonzero((run_of == r) & (counts[:, 5] > 0)) for r in run_ids])

    # Try TRIALS random run-to-fold assignments. Score = squared error of each
    # fold's image fraction from 1/K. Keep the best feasible one (puddle and
    # obstacle minima met in every fold); if none is feasible, keep the best
    # overall and record constraints_met = False.
    rng = np.random.default_rng(SEED)
    best = {True: (np.inf, None), False: (np.inf, None)}  # feasible? -> (score, folds)
    for _ in range(0, TRIALS, 4096):
        folds = rng.integers(0, K, size=(4096, len(run_ids)))
        member = np.stack([folds == k for k in range(K)], axis=1).astype(int)
        totals, n_puddle, n_obstacle = (member @ v for v in (sizes, puddle, obstacle))
        feasible = ((n_puddle >= MIN_PUDDLE_IMAGES).all(axis=1)
                    & (n_obstacle >= MIN_OBSTACLE_IMAGES).all(axis=1))
        score = np.square(totals / sizes.sum() - 1 / K).sum(axis=1)
        for flag, mask in ((True, feasible), (False, np.ones_like(feasible))):
            if mask.any():
                candidate = np.flatnonzero(mask)[score[mask].argmin()]
                if score[candidate] < best[flag][0]:
                    best[flag] = (score[candidate], folds[candidate].copy())
    best_feasible = best[True][1] is not None
    best = best[True][1] if best_feasible else best[False][1]
    fold_of_run = dict(zip(run_ids, best.tolist()))
    summary = [{"fold": k,
                "runs": [r for r in run_ids if fold_of_run[r] == k],
                "images": int(sizes[best == k].sum()),
                "puddle_images": int(puddle[best == k].sum()),
                "obstacle_images": int(obstacle[best == k].sum())} for k in range(K)]
    return {iid: fold_of_run[frozen[iid][1]] for iid in iids}, summary, best_feasible


def score(model, data, scheme, iids, seed):
    predictions = {}
    for iid in iids:
        rows = np.flatnonzero(data["iid"] == iid)
        rows = rows[np.argsort(data["region_id"][rows])]
        predictions[iid] = model.predict(data["X"][rows]).astype(np.uint8)
    return score_scheme(scheme, iids, predictions, final_test=True, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-approved", action="store_true",
                        help="Required: this uses split_v1 TEST images")
    if not parser.parse_args().protocol_approved:
        raise SystemExit("Refusing to run: needs an approved, committed test protocol.")

    fold_of, folds_summary, feasible = assign_folds()
    (RESULTS_DIR / "kfold_folds.json").write_text(json.dumps(
        {"seed": SEED, "trials": TRIALS, "constraints_met": feasible,
         "min_puddle_images": MIN_PUDDLE_IMAGES, "min_obstacle_images": MIN_OBSTACLE_IMAGES,
         "folds": folds_summary}, indent=2) + "\n")
    print("Folds:", folds_summary, "constraints met:", feasible, flush=True)

    rows = []
    for name, spec in SPECS.items():
        data, hand_columns = load_features(spec["scheme"], spec["featset"])
        image_fold = np.array([fold_of[str(iid)] for iid in data["iid"]])
        for k in range(K):
            val_fold = (k + 1) % K
            fold_data = dict(data)
            fold_data["split"] = np.where(image_fold == k, "test",
                                          np.where(image_fold == val_fold, "val", "train"))
            indices, _ = capped_indices(fold_data, spec["cap"], SEED)
            model = make_pipeline(estimators(CONFIG, SEED)[spec["clf"]], hand_columns, CONFIG)
            model.set_params(**spec["params"])
            model.fit(data["X"][indices], data["label"][indices])
            test_iids = sorted(i for i, f in fold_of.items() if f == k)
            train_iids = sorted(i for i, f in fold_of.items() if f not in (k, val_fold))
            test = score(model, data, spec["scheme"], test_iids, SEED)
            train = score(model, data, spec["scheme"], train_iids, SEED)
            row = {"pipeline": name, "test_fold": k, "val_fold": val_fold,
                   "n_train_images": len(train_iids), "n_test_images": len(test_iids),
                   "n_train_regions": len(indices),
                   "test_miou": test["miou"], "test_miou_fixed8": test["miou_fixed8"],
                   "test_macro_f1": test["macro_f1"],
                   "test_unsafe_fraction": test["unsafe_traversable_fraction"],
                   "train_miou": train["miou"], "train_macro_f1": train["macro_f1"]}
            print(row, flush=True)
            rows.append(row)
            write_csv(RESULTS_DIR / "kfold_consistency.csv", rows)


if __name__ == "__main__":
    main()
