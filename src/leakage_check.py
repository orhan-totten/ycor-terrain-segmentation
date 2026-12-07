"""Session (run-grouped) split vs per-image random split on TRAIN+VAL.

Usage: python -m src.leakage_check

Only the split changes; hyperparameters, features and scoring are those of
split_v1. TEST images are not used. Each seed sets the split, the per-class
sampling and the model seed.
"""

import numpy as np

from .classical import (capped_indices, estimators, load_features, make_pipeline,
                        write_csv)
from .config import RESULTS_DIR
from .region_eval import score_scheme
from .regions import load_split

SEEDS = (42, 43, 44)
N_TRAIN = 753  # split_v1 TRAIN size; the remaining 162 TRAIN+VAL images form VAL

# Hyperparameters taken from results/classical/<cell>/summary.json (split_v1).
PIPELINES = {
    "grid32_hand_rf": dict(scheme="grid32", featset="hand", clf="rf",
                           params={"clf__max_depth": 20, "clf__n_estimators": 500},
                           cap=5000),
    "sam1_sam2enc_svc_balanced": dict(scheme="sam1", featset="sam2enc", clf="svc",
                                      params={"clf__C": 1.0, "clf__gamma": "scale",
                                              "clf__class_weight": "balanced"},
                                      cap=1500),
}
CONFIG = {"lr_max_iter": 1000, "mlp_max_iter": 200, "mlp_patience": 15,
          "svc_cache_mb": 512, "pca": "none"}  # as configs/classical.yaml


def random_split(seed):
    """Per-image random TRAIN/VAL assignment of split_v1 TRAIN+VAL images."""
    frozen = load_split()
    pool = sorted(iid for iid, (name, _) in frozen.items() if name in ("train", "val"))
    shuffled = np.random.default_rng(seed).permutation(pool)
    return {**{iid: "train" for iid in shuffled[:N_TRAIN]},
            **{iid: "val" for iid in shuffled[N_TRAIN:]}}


def evaluate(data, hand_columns, spec, split_name, seed):
    """Fit on the given TRAIN images, score full-res pixels on its VAL images."""
    data = dict(data)
    if split_name == "random":
        assignment = random_split(seed)
        # Test rows keep the label "test", so capped_indices never samples them.
        data["split"] = np.array([assignment.get(str(i), "test") for i in data["iid"]])
    indices, _ = capped_indices(data, spec["cap"], seed)
    model = make_pipeline(estimators(CONFIG, seed)[spec["clf"]], hand_columns, CONFIG)
    model.set_params(**spec["params"])
    if spec["clf"] == "rf":
        model.set_params(clf__random_state=seed, clf__n_jobs=4)
    model.fit(data["X"][indices], data["label"][indices])

    val_iids = sorted(set(str(i) for i in data["iid"][data["split"] == "val"]))
    predictions = {}
    for iid in val_iids:
        rows = np.flatnonzero(data["iid"] == iid)
        rows = rows[np.argsort(data["region_id"][rows])]
        predictions[iid] = model.predict(data["X"][rows]).astype(np.uint8)
    metrics = score_scheme(spec["scheme"], val_iids, predictions, seed=seed)
    frozen = load_split()
    train_runs = {frozen[str(i)][1] for i in data["iid"][indices]}
    val_runs = {frozen[i][1] for i in val_iids}
    return {"split": split_name, "seed": seed,
            "n_train_images": int(np.unique(data["iid"][data["split"] == "train"]).size),
            "n_val_images": len(val_iids), "n_train_regions": len(indices),
            "val_runs_also_in_train": len(val_runs & train_runs),
            "val_runs": len(val_runs),
            "val_miou": metrics["miou"], "val_miou_fixed8": metrics["miou_fixed8"],
            "val_macro_f1": metrics["macro_f1"],
            "val_pixel_accuracy": metrics["pixel_accuracy"],
            "val_unsafe_fraction": metrics["unsafe_traversable_fraction"]}


def main():
    rows = []
    for name, spec in PIPELINES.items():
        data, hand_columns = load_features(spec["scheme"], spec["featset"])
        for split_name in ("session", "random"):
            for seed in SEEDS:
                row = {"pipeline": name, **evaluate(data, hand_columns, spec,
                                                     split_name, seed)}
                print(row, flush=True)
                rows.append(row)
                write_csv(RESULTS_DIR / "leakage_check.csv", rows)  # after every row


if __name__ == "__main__":
    main()
