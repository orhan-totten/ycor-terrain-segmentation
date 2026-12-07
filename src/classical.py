"""Grouped classical-model search and full-resolution region evaluation.

Usage: ``python -m src.classical --scheme grid32
--featset hand --config configs/classical.yaml``. Selection uses TRAIN grouped
CV; VAL is a pixel-level audit. TEST is scored only with --final-test.
"""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from tqdm import tqdm

from .classes import SHORT_NAMES
from .config import CACHE_DIR, RESULTS_DIR, ROOT, SEED, set_seed
from .evaluate import confusion_matrix, metrics_from_confusion
from .plotting import plt, save_fig, width_inches
from .region_eval import score_scheme
from .regions import load_region_map, load_split


class TrainLog1p(TransformerMixin, BaseEstimator):
    """Transformations: learn skewness and offsets inside each TRAIN fold.

    A train-minimum offset makes negative hand features valid for log1p.
    Later values below that minimum are clipped to zero before log1p.
    Encoder features are never transformed. Constants have zero skewness.
    """

    def __init__(self, hand_columns=(), threshold=2.0):
        self.hand_columns = hand_columns
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        columns = np.asarray(self.hand_columns, dtype=int)
        values = X[:, columns].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            skewness = skew(values, axis=0, bias=False)
        self.columns_ = columns[np.nan_to_num(skewness) > self.threshold]
        self.offsets_ = np.maximum(0, -X[:, self.columns_].min(axis=0))
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        X[:, self.columns_] = np.log1p(
            np.maximum(X[:, self.columns_] + self.offsets_, 0))
        return X


class BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Fold-local balanced weights for estimators without class_weight.

    Uniform LDA priors replace empirical priors (equal class influence).
    MLP uses balanced sample weights, requiring sklearn >= 1.7.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        if isinstance(self.estimator_, LinearDiscriminantAnalysis):
            self.estimator_.set_params(priors=np.full(len(np.unique(y)),
                                                     1 / len(np.unique(y))))
            self.estimator_.fit(X, y)
        else:
            self.estimator_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


class FoldSMOTE(BaseEstimator):
    """SMOTE with k bounded by the current training fold's minority size.

    A singleton has no neighbour: fail explicitly rather than silently replace
    SMOTE with duplication. The comparison CSV records that failed method.
    """

    def __init__(self, random_state=SEED, k_neighbors=5):
        self.random_state = random_state
        self.k_neighbors = k_neighbors

    def fit_resample(self, X, y):
        _, counts = np.unique(y, return_counts=True)
        if counts.min() < 2:
            raise ValueError("SMOTE needs at least two rows per class in each training fold")
        self.sampler_ = SMOTE(random_state=self.random_state,
                              k_neighbors=min(self.k_neighbors, int(counts.min()) - 1))
        return self.sampler_.fit_resample(X, y)


def load_features(scheme, featset):
    """Load caches, enforcing unique keys and exact row alignment for both."""
    def read(kind):
        with np.load(CACHE_DIR / "features" / f"{scheme}_{kind}.npz",
                     allow_pickle=False) as archive:
            data = {key: archive[key] for key in
                    ("X", "names", "iid", "region_id", "label", "purity",
                     "void_frac", "area", "split", "run_id")}
        n, f = data["X"].shape
        if data["names"].shape != (f,) or any(
                data[k].shape != (n,) for k in data if k not in ("X", "names")):
            raise ValueError("Malformed feature-cache dimensions")
        if not np.isfinite(data["X"]).all():
            raise ValueError("Feature cache contains NaN/inf; repair extraction first")
        keys = list(zip(data["iid"].astype(str), data["region_id"].tolist()))
        if len(set(keys)) != n:
            raise ValueError("Duplicate (iid, region_id) in feature cache")
        return data, keys

    data, keys = read("hand" if featset == "both" else featset)
    n_hand = data["X"].shape[1] if featset != "sam2enc" else 0
    if featset == "both":
        encoder, enc_keys = read("sam2enc")
        lookup = {key: index for index, key in enumerate(enc_keys)}
        if set(keys) != set(enc_keys):
            raise ValueError("Hand/encoder region keys differ; refusing an inner join")
        order = np.array([lookup[key] for key in keys])
        for key in ("label", "purity", "void_frac", "area", "split", "run_id"):
            if not np.array_equal(data[key], encoder[key][order]):
                raise ValueError(f"Hand/encoder metadata disagree: {key}")
        data["X"] = np.hstack((data["X"], encoder["X"][order]))
        data["names"] = np.concatenate((data["names"], encoder["names"]))
    frozen = load_split()
    for iid, split, run in zip(data["iid"], data["split"], data["run_id"]):
        if frozen.get(str(iid)) != (str(split), int(run)):
            raise ValueError(f"Cache disagrees with frozen split/run: {iid}")
    if np.any((data["label"] < 0) | (data["label"] > 8)):
        raise ValueError("Region labels must be in 0..8")
    return data, tuple(range(n_hand))


def class_counts(labels):
    return {str(c): int(np.count_nonzero(labels == c)) for c in range(1, 9)}


def capped_indices(data, cap, seed):
    """Big data: reproducible stratified region sampling, never VAL/TEST."""
    keep = ((data["split"] == "train") & (data["void_frac"] <= 0.5)
            & (data["purity"] >= 0.6) & (data["label"] != 0))
    rng = np.random.default_rng(seed)
    if cap < 1:
        raise ValueError("Per-class caps must be positive")
    samples = [rng.permutation(np.flatnonzero(keep & (data["label"] == c)))[:cap]
               for c in range(1, 9)]
    indices = np.sort(np.concatenate(samples))
    if len(np.unique(data["label"][indices])) < 2:
        raise ValueError("At least two TRAIN classes are required")
    audit = {"all_train": class_counts(data["label"][data["split"] == "train"]),
             "eligible": class_counts(data["label"][keep]),
             "sampled": class_counts(data["label"][indices]),
             "all_train_rows": int(np.count_nonzero(data["split"] == "train")),
             "eligible_rows": int(np.count_nonzero(keep)),
             "sampled_rows": int(len(indices)),
             "dropped_by_rule": int(np.count_nonzero(
                 (data["split"] == "train") & ~keep)), "cap_per_class": cap}
    return indices, audit


def grouped_folds(y, groups, n_splits):
    if n_splits < 2 or len(np.unique(groups)) < n_splits:
        raise ValueError(f"Need at least {n_splits} sampled TRAIN runs for GroupKFold")
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups))
    for train, valid in folds:
        if len(np.unique(y[train])) < 2:
            raise ValueError("A grouped training fold has fewer than two classes")
        assert not set(groups[train]) & set(groups[valid])
    return folds


def region_metric(estimator, X, y, metric="macro_f1", class_id=None):
    """Use shared metrics even for CV; void never enters training/CV."""
    if class_id is not None and not np.any(y == class_id):
        return np.nan  # Recall is undefined without true minority examples.
    metrics = metrics_from_confusion(confusion_matrix(y, estimator.predict(X)))
    value = metrics[metric] if class_id is None else metrics[metric][class_id - 1]
    return np.nan if value is None else value


def puddle_recall(estimator, X, y):
    return region_metric(estimator, X, y, "recall", 4)


def obstacle_recall(estimator, X, y):
    return region_metric(estimator, X, y, "recall", 5)


def make_pipeline(estimator, hand_columns, config, sampler=None):
    steps = [("log", TrainLog1p(hand_columns)), ("scale", StandardScaler())]
    # PCA is fitted independently on each training fold, like scaling.
    components = config.get("pca")
    if components is not None and str(components).lower() != "none":
        steps.append(("pca", PCA(n_components=int(components), svd_solver="full")))
    if sampler is not None:
        steps.append(("resample", sampler))
    return Pipeline(steps + [("clf", estimator)])


def estimators(config, seed):
    return {
        # Ridge penalty: C = 1/lambda. lbfgs uses multinomial softmax for >2 classes.
        "lr": LogisticRegression(solver="lbfgs", C=1.0,
                                 max_iter=config.get("lr_max_iter", 1000)),
        # Fisher LDA; shrinkage stabilises correlated features.
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        # Random Forest; parallelism is at the search level, not nested.
        "rf": RandomForestClassifier(random_state=seed, n_jobs=1),
        # Kernel SVC costs at least O(n^2); use the smaller configurable cap.
        "svc": SVC(kernel="rbf", cache_size=config.get("svc_cache_mb", 512)),
        # ReLU / Adam / softmax cross-entropy; validation loss early stopping.
        "mlp": MLPClassifier(activation="relu", solver="adam", early_stopping=True,
                             random_state=seed, max_iter=config.get("mlp_max_iter", 200),
                             n_iter_no_change=config.get("mlp_patience", 15)),
    }


def search_grid(name, config):
    grid = dict(config["grids"].get(name, {}))
    if "hidden_layer_sizes" in grid:
        grid["hidden_layer_sizes"] = [tuple(v) for v in grid["hidden_layer_sizes"]]
    return {f"clf__{key}": values for key, values in grid.items()}


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def predict_split(model, data, scheme, split):
    """Require exact coverage of every frozen image and region; no drop rule."""
    iids = sorted(iid for iid, (name, _) in load_split().items() if name == split)
    predictions = {}
    for iid in tqdm(iids, desc=f"Predict {split}", disable=None):
        rows = np.flatnonzero(data["iid"] == iid)
        rows = rows[np.argsort(data["region_id"][rows])]
        n_regions = int(load_region_map(scheme, iid).max()) + 1
        if not np.array_equal(data["region_id"][rows], np.arange(n_regions)):
            raise ValueError(f"Missing/extra evaluation regions for {iid}")
        predictions[iid] = model.predict(data["X"][rows]).astype(np.uint8)
    return iids, predictions


def imbalance_comparison(model, X, y, folds, config, seed):
    """Same chosen hyperparameters and rows; resample only within fold TRAIN."""
    rows, fitted = [], {}
    scoring = {"macro_f1": region_metric, "puddle_recall": puddle_recall,
               "obstacle_recall": obstacle_recall}
    for method in tqdm(("none", "balanced", "undersample", "smote"),
                       desc="Imbalance", disable=None):
        candidate = clone(model)
        estimator = candidate.named_steps["clf"]
        if method == "balanced":
            if "class_weight" in estimator.get_params():
                candidate.set_params(clf__class_weight="balanced")
            else:
                candidate.set_params(clf=BalancedClassifier(estimator))
        if method in ("undersample", "smote"):
            sampler = (RandomUnderSampler(random_state=seed) if method == "undersample"
                       else FoldSMOTE(seed, config.get("smote_k_neighbors", 5)))
            candidate.steps.insert(-1, ("resample", sampler))
        start = time.perf_counter()
        row = {"method": method}
        try:
            scores = cross_validate(candidate, X, y, cv=folds, scoring=scoring,
                                    n_jobs=config.get("n_jobs", 1), error_score="raise")
            for metric in scoring:
                values = scores[f"test_{metric}"]
                finite = values[np.isfinite(values)]
                row[f"cv_{metric}"] = float(finite.mean()) if len(finite) else None
                row[f"cv_{metric}_std"] = float(finite.std()) if len(finite) else None
                row[f"{metric}_defined_folds"] = len(finite)
            start_fit = time.perf_counter()
            candidate.fit(X, y)
            row["refit_seconds"] = time.perf_counter() - start_fit
            row["status"] = "ok"
            fitted[method] = candidate
        except ValueError as error:
            # E.g. SMOTE singleton: disclose failure, never invent a score.
            row.update(status="failed", error=str(error))
        row["total_seconds"] = time.perf_counter() - start
        rows.append(row)
    if not fitted:
        raise ValueError("Every imbalance candidate failed")
    chosen = max((r for r in rows if r["status"] == "ok"),
                 key=lambda r: r["cv_macro_f1"])["method"]
    return rows, fitted[chosen], chosen


def figures(prefix, curve, imbalance, metrics):
    fig, ax = plt.subplots(figsize=(width_inches(), 3.5))
    curve = sorted(curve, key=lambda row: row["C"])
    for key, label in (("train_macro_f1", "Train"), ("cv_macro_f1", "Grouped CV")):
        ax.plot([r["C"] for r in curve], [r[key] for r in curve], "o-", label=label)
    ax.set(xscale="log", xlabel="C (inverse L2 strength)", ylabel="Region macro-F1")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, prefix + "_lr_curve")
    fig, ax = plt.subplots(figsize=(width_inches(), 3.5))
    x = np.arange(len(imbalance))
    for i, (key, label) in enumerate((("macro_f1", "Macro-F1"),
                                      ("puddle_recall", "Puddle recall"),
                                      ("obstacle_recall", "Obstacle recall"))):
        ax.bar(x + (i - 1) * .25,
               [r.get(f"cv_{key}") if r.get(f"cv_{key}") is not None else np.nan
                for r in imbalance], width=.25, label=label)
    labels = [r["method"] + ("\n(failed)" if r["status"] != "ok" else "")
              for r in imbalance]
    ax.set(xticks=x, xticklabels=labels, ylabel="Grouped CV region score", ylim=(0, 1))
    ax.legend(fontsize=11)
    fig.tight_layout()
    save_fig(fig, prefix + "_imbalance")
    fig, ax = plt.subplots(figsize=(width_inches(), 5.5))
    cm = np.asarray(metrics["row_normalised_confusion"])[1:, 1:]
    image = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=range(8), yticks=range(8), xticklabels=SHORT_NAMES[1:],
           yticklabels=SHORT_NAMES[1:], xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(image, ax=ax, label="Fraction of true-class pixels")
    fig.tight_layout()
    save_fig(fig, prefix + "_confusion")


def run(scheme, featset, config, final_test=False):
    seed = int(config.get("seed", SEED))
    set_seed(seed)
    data, hand_columns = load_features(scheme, featset)
    output = RESULTS_DIR / "classical" / f"{scheme}_{featset}"
    output.mkdir(parents=True, exist_ok=True)
    models, details, audits, indices_by_model = {}, {}, {}, {}
    search_rows, curve = [], []
    for name, estimator in tqdm(estimators(config, seed).items(),
                                desc="Classifiers", disable=None):
        cap = config.get("svc_cap_per_class", 1500) if name == "svc" else config.get("cap_per_class", 5000)
        indices, audits[name] = capped_indices(data, cap, seed)
        indices_by_model[name] = indices
        X, y, groups = (data[k][indices] for k in ("X", "label", "run_id"))
        folds = grouped_folds(y, groups, config.get("folds", 5))
        search = GridSearchCV(make_pipeline(estimator, hand_columns, config),
                              search_grid(name, config), cv=folds, scoring=region_metric,
                              return_train_score=True, n_jobs=config.get("n_jobs", 1),
                              pre_dispatch="2*n_jobs", error_score="raise")
        start = time.perf_counter()
        search.fit(X, y)
        elapsed = time.perf_counter() - start
        models[name] = search.best_estimator_
        details[name] = {"best_params": search.best_params_,
                         "cv_macro_f1": search.best_score_, "search_seconds": elapsed,
                         "refit_seconds": search.refit_time_, "n_train": len(indices),
                         "train_runs": sorted(np.unique(groups).tolist()),
                         "folds": [{"train_runs": np.unique(groups[t]).tolist(),
                                    "valid_runs": np.unique(groups[v]).tolist()}
                                   for t, v in folds]}
        for j, params in enumerate(search.cv_results_["params"]):
            scores = search.cv_results_
            row = {"classifier": name, "params": json.dumps(params),
                   "train_macro_f1": scores["mean_train_score"][j],
                   "cv_macro_f1": scores["mean_test_score"][j],
                   "cv_std": scores["std_test_score"][j],
                   "mean_fit_seconds": scores["mean_fit_time"][j],
                   "rank": int(scores["rank_test_score"][j])}
            search_rows.append(row)
            if name == "lr":
                curve.append({"C": params["clf__C"], **row})
        write_csv(output / "search.csv", search_rows)
    write_csv(output / "lr_C_curve.csv", curve)

    best_name = max(details, key=lambda name: details[name]["cv_macro_f1"])
    indices = indices_by_model[best_name]
    X, y, groups = (data[k][indices] for k in ("X", "label", "run_id"))
    folds = grouped_folds(y, groups, config.get("folds", 5))
    imbalance, best_model, best_method = imbalance_comparison(
        models[best_name], X, y, folds, config, seed)
    write_csv(output / "imbalance.csv", imbalance)
    # All five baseline models receive full-resolution VAL metrics. The chosen
    # imbalance variant is also audited; neither choice uses VAL or TEST scores.
    val_metrics = {}
    for name, model in {**models, "best": best_model}.items():
        iids, predictions = predict_split(model, data, scheme, "val")
        metrics = score_scheme(scheme, iids, predictions, seed=seed)
        metrics.update(classifier=best_name if name == "best" else name,
                       imbalance=best_method if name == "best" else "none")
        write_json(output / f"val_metrics_{name}.json", metrics)
        val_metrics[name] = metrics
    # RF importances are explicitly named in the space actually fitted by RF.
    rf = models["rf"]
    names = ([f"PC{i + 1}" for i in range(rf.named_steps["pca"].n_components_)]
             if "pca" in rf.named_steps else data["names"].tolist())
    importances = sorted([{"feature": str(n), "importance": float(v),
                           "space": "PCA" if "pca" in rf.named_steps else "feature"}
                          for n, v in zip(names, rf.named_steps["clf"].feature_importances_)],
                         key=lambda row: row["importance"], reverse=True)
    write_csv(output / "rf_importances.csv", importances)
    prefix = f"classical_{scheme}_{featset}"
    figures(prefix, curve, imbalance, val_metrics["best"])
    checkpoint = Path(r"C:\ml\me52042\checkpoints\classical") / f"{scheme}_{featset}.joblib"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, checkpoint)
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_hash = None
    summary = {"scheme": scheme, "featset": featset, "config": config,
               "git_hash": git_hash, "seed": seed, "sample_counts": audits,
               "classifiers": details, "best_classifier": best_name,
               "best_imbalance": best_method, "selection": "TRAIN grouped CV macro-F1",
               "checkpoint": str(checkpoint), "val_metrics": val_metrics["best"],
               "log_features": [str(data["names"][i]) for i in best_model.named_steps["log"].columns_],
               "log_policy": "train skew > 2; log1p(max(x + train offset, 0)); hand only",
               "limitations": ["SVC uses a smaller per-class cap because kernel fit is at least quadratic.",
                               "MLP early stopping uses an internal row split within fold TRAIN; outer CV remains run grouped.",
                               "Bootstrap CI resamples images, not runs.",
                               "Minority CV recall averages only folds where that class is defined."]}
    if final_test:
        iids, predictions = predict_split(best_model, data, scheme, "test")
        metrics = score_scheme(scheme, iids, predictions, final_test=True, seed=seed)
        write_json(output / "test_metrics_best.json", metrics)
        summary["test_metrics"] = metrics
    write_json(output / "summary.json", summary)
    print(f"Best: {best_name}/{best_method}; VAL mIoU={val_metrics['best']['miou']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", required=True, choices=("grid32", "sam1", "sam2"))
    parser.add_argument("--featset", required=True, choices=("hand", "sam2enc", "both"))
    parser.add_argument("--config", default="configs/classical.yaml")
    parser.add_argument("--final-test", action="store_true",
                        help="Explicitly permit the final, best-model TEST evaluation")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text())
    run(args.scheme, args.featset, config, args.final_test)


if __name__ == "__main__":
    # Keep custom estimators' joblib import paths stable when invoked with -m.
    from .classical import main as entrypoint
    entrypoint()
