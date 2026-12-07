"""PCA, Fisher LDA and K-means on cached region features.

Run: python -m src.dimred --scheme grid32 --featset hand
These are region-level diagnostics, not full-resolution segmentation scores.
No TEST features are transformed, fitted or scored.
"""

import argparse
import csv
import inspect
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import skew
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import yaml

from .classes import RGB, SHORT_NAMES
from .config import CACHE_DIR, RESULTS_DIR, ROOT, set_seed
from .evaluate import confusion_matrix, metrics_from_confusion
from .plotting import OKABE_ITO, save_fig, width_inches
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


DEFAULTS = {
    "seed": 42, "per_class_cap": 3000, "lda_plot_max_points": 4000,
    "kmeans_n_init": 10, "kmeans_max_iter": 300,
    "rfe_estimator": "logistic_regression", "rfe_step": 1,
    "rfe_rf_n_estimators": 100, "rfe_rf_n_jobs": 1,
}
FAMILIES = ("stat_", "fft_", "lbp_", "glcm_", "inter_", "pos_", "sam_")


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        supplied = yaml.safe_load(stream) or {}
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    config = {**DEFAULTS, **supplied}
    for key in DEFAULTS:
        if key == "rfe_estimator":
            continue
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f"{key} must be an integer")
        if config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}: {config[key]}")
    if config["lda_plot_max_points"] > 4000:
        raise ValueError("lda_plot_max_points must be <= 4000")
    if config["rfe_estimator"] not in ("logistic_regression", "random_forest"):
        raise ValueError("rfe_estimator must be logistic_regression or random_forest")
    return config


def counts(y):
    return {str(c): int(np.count_nonzero(y == c)) for c in range(1, 9)}


def stratified_cap(y, cap, rng):
    """Random under-sampling with an explicit maximum per class."""
    selected = []
    for c in range(1, 9):
        rows = np.flatnonzero(y == c)
        selected.extend(rng.choice(rows, min(cap, len(rows)), replace=False))
    return np.sort(np.asarray(selected, dtype=int))


def load_samples(path, cap, rng):
    with np.load(path, allow_pickle=False) as data:
        required = {"X", "names", "iid", "region_id", "label", "purity",
                    "void_frac", "area", "split", "run_id"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Missing contract arrays: {sorted(missing)}")
        split = data["split"].astype(str)
        n = len(split)
        for key in required - {"X", "names"}:
            if data[key].shape != (n,):
                raise ValueError(f"{key} must have one entry per region")
        names = data["names"].astype(str)
        x = data["X"]  # NPZ decompresses X; only TRAIN/VAL rows are selected below.
        if x.ndim != 2 or x.shape != (n, len(names)) or len(names) < 2:
            raise ValueError("Expected X (n,F) with F >= 2 and matching names")
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique")
        y = data["label"]
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("Region labels must be integers")
        eligible = ((data["void_frac"] <= 0.5) & (data["purity"] >= 0.6)
                    & (y >= 1) & (y <= 8))
        train = np.flatnonzero((split == "train") & eligible)
        val = np.flatnonzero((split == "val") & eligible)
        train_counts = counts(y[train])
        train = train[stratified_cap(y[train], cap, rng)]
        if len(train) < 16 or len(val) == 0 or len(np.unique(y[train])) < 3:
            raise ValueError("Need >=16 eligible TRAIN rows, >=3 TRAIN classes and nonempty VAL")
        xt = np.array(x[train], dtype=np.float64)
        xv = np.array(x[val], dtype=np.float64)
        yt, yv = y[train].copy(), y[val].copy()
        summary = {"train_eligible_per_class": train_counts,
                   "train_used_per_class": counts(yt), "val_used_per_class": counts(yv),
                   "train_used": len(train), "val_used": len(val),
                   "train_dropped_by_rule": int(np.count_nonzero(split == "train")
                                                - sum(train_counts.values())),
                   "val_dropped_by_rule": int(np.count_nonzero(split == "val") - len(val))}
    if not np.isfinite(xt).all() or not np.isfinite(xv).all():
        raise ValueError("Eligible TRAIN/VAL features must be finite; no silent imputation")
    return xt, xv, yt, yv, names, summary


def preprocess(xt, xv, names):
    """Transformations and z-scores, learned from the sampled TRAIN only."""
    # Compute skew only for nonconstant columns to avoid precision warnings.
    variable = np.ptp(xt, axis=0) > 0
    skewness = np.zeros(xt.shape[1])
    skewness[variable] = skew(xt[:, variable], axis=0, bias=False)
    selected = skewness > 2
    shifts = np.maximum(0, -xt.min(axis=0))
    clipped = {}
    for j in np.flatnonzero(selected):
        # Signed descriptors/encoder channels can be negative. A TRAIN minimum
        # shift makes log1p well-defined; VAL never changes that fitted shift.
        clipped[str(names[j])] = int(np.count_nonzero(xv[:, j] + shifts[j] < 0))
        xt[:, j] = np.log1p(xt[:, j] + shifts[j])
        xv[:, j] = np.log1p(np.maximum(0, xv[:, j] + shifts[j]))
    scaler = StandardScaler().fit(xt)
    info = {"fit_split": "eligible capped train", "skewness_threshold": 2,
            "train_skewness": dict(zip(names, skewness.tolist())),
            "log1p_features": names[selected].tolist(),
            "log1p_shifts": dict(zip(names[selected], shifts[selected].tolist())),
            "val_values_clipped_to_train_log_floor": clipped,
            "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()}
    return scaler.transform(xt), scaler.transform(xv), info


def logistic(seed):
    kwargs = dict(C=1.0, class_weight="balanced", max_iter=2000,
                  solver="lbfgs", random_state=seed)
    # New sklearn releases always use multinomial loss with lbfgs for >2 classes.
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = "multinomial"
    return LogisticRegression(**kwargs)


def region_scores(y, prediction):
    """Use shared evaluation, retaining only region-relevant metric fields."""
    metrics = metrics_from_confusion(confusion_matrix(y, prediction))
    keys = ("macro_f1", "precision", "recall", "f1", "support", "confusion", "class_ids")
    return {key: metrics[key] for key in keys}


def pca_analysis(xt, xv, yt, yv, seed, prefix):
    # Covariance eigenvectors via full SVD, explained variance >=95%.
    pca = PCA(svd_solver="full").fit(xt)
    ratios = pca.explained_variance_ratio_
    if not np.isfinite(ratios).all():
        raise ValueError("PCA is undefined for zero total TRAIN variance")
    cumulative = np.cumsum(ratios)
    n95 = min(len(ratios), int(np.searchsorted(cumulative, 0.95) + 1))
    components = np.arange(1, len(ratios) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(width_inches(), 2.7), constrained_layout=True)
    axes[0].plot(components, ratios * 100, ".-")
    axes[0].set(xlabel="Principal component (index)", ylabel="Explained variance (%)")
    axes[1].plot(components, cumulative * 100)
    axes[1].axhline(95, color="0.4", linestyle="--")
    axes[1].axvline(n95, color="0.4", linestyle=":", label=f"95%: {n95} components")
    axes[1].set(xlabel="Number of PCA components", ylabel="Cumulative variance (%)")
    axes[1].legend()
    save_fig(fig, prefix + "_scree")
    train_pc, val_pc = pca.transform(xt), pca.transform(xv)
    ks, k = [], 2
    while k < len(ratios):
        ks.append(k)
        k *= 2
    ks.append(len(ratios))
    curve = []
    for k in tqdm(ks, desc="PCA curse of dimensionality", disable=None):
        model = logistic(seed).fit(train_pc[:, :k], yt)
        curve.append({"components": k, "val_region_metrics":
                      region_scores(yv, model.predict(val_pc[:, :k]))})
    fig, ax = plt.subplots(figsize=(width_inches(), 3.8), constrained_layout=True)
    ax.plot(ks, [row["val_region_metrics"]["macro_f1"] for row in curve], "o-")
    ax.set(xlabel="Number of PCA components", ylabel="VAL region macro-F1 (fraction)", ylim=(0, 1))
    save_fig(fig, prefix + "_curse")
    return {"explained_variance": pca.explained_variance_.tolist(),
            "explained_variance_ratio": ratios.tolist(), "cumulative_variance": cumulative.tolist(),
            "components_95_percent": n95, "all_components": len(ratios),
            "all_components_note": "min(n_train, n_features); full feature span when n_train >= n_features",
            "curse_curve": curve}


def lda_analysis(xt, xv, yt, yv, config, rng, prefix):
    # Fisher LDA: c-1=7 is the maximum for eight classes. Its unimodal
    # Gaussian/shared-covariance assumptions are limitations to examine.
    model = LinearDiscriminantAnalysis(n_components=2).fit(xt, yt)
    # Equal per-class plot cap guarantees <=4000 points and represents minorities.
    cap = max(1, config["lda_plot_max_points"] // len(np.unique(yt)))
    indices = stratified_cap(yt, cap, rng)[:config["lda_plot_max_points"]]
    projection = model.transform(xt[indices])
    if projection.shape[1] < 2:
        raise ValueError("TRAIN data has fewer than two discriminant directions")
    fig, ax = plt.subplots(figsize=(width_inches(), 4.0), constrained_layout=True)
    for c in np.unique(yt):
        points = projection[yt[indices] == c]
        ax.scatter(points[:, 0], points[:, 1], s=8, alpha=0.5,
                   color=RGB[c] / 255, label=SHORT_NAMES[c])
    ax.set(xlabel="LD1 (dimensionless)", ylabel="LD2 (dimensionless)",
           title="Fisher LDA: at most c - 1 = 7 dimensions for eight classes")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2)
    save_fig(fig, prefix + "_lda")
    return {"max_dimensions_eight_classes": 7,
            "max_dimensions_observed_classes": min(xt.shape[1], len(np.unique(yt)) - 1),
            "plot_points": len(indices), "plot_per_class": counts(yt[indices]),
            "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
            "val_region_metrics": region_scores(yv, model.predict(xv))}


def kmeans_analysis(xt, yt, config, prefix):
    # Unsupervised K-means: labels are used only for post-fit comparison.
    elbow, contingency = [], None
    for k in tqdm(range(2, 17), desc="K-means elbow", disable=None):
        model = KMeans(n_clusters=k, random_state=config["seed"],
                       n_init=config["kmeans_n_init"], max_iter=config["kmeans_max_iter"]).fit(xt)
        elbow.append({"k": k, "inertia": float(model.inertia_), "iterations": int(model.n_iter_)})
        if k == 8:
            contingency = np.zeros((8, 8), dtype=np.int64)
            np.add.at(contingency, (model.labels_, yt.astype(int) - 1), 1)
            purity = float(contingency.max(axis=1).sum() / len(yt))
            ari = float(adjusted_rand_score(yt, model.labels_))
    fig, ax = plt.subplots(figsize=(width_inches(), 3.8), constrained_layout=True)
    ax.plot([row["k"] for row in elbow], [row["inertia"] for row in elbow], "o-")
    ax.set(xlabel="Number of clusters, k", ylabel="Inertia (sum of squared z-score distances)")
    save_fig(fig, prefix + "_elbow")
    totals = contingency.sum(axis=1, keepdims=True)
    normalised = np.divide(contingency, totals, out=np.zeros_like(contingency, dtype=float), where=totals != 0)
    fig, ax = plt.subplots(figsize=(width_inches(), 4.5), constrained_layout=True)
    im = ax.imshow(normalised, vmin=0, vmax=1, cmap="Blues")
    ax.set(xlabel="True region class", ylabel="Cluster (index)", yticks=np.arange(8),
           xticks=np.arange(8), xticklabels=SHORT_NAMES[1:])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(im, ax=ax, label="Within-cluster class fraction")
    save_fig(fig, prefix + "_kmeans_contingency")
    return {"elbow": elbow, "k8_purity": purity, "k8_adjusted_rand_index": ari,
            "k8_contingency": contingency.tolist(),
            "k8_row_normalised_contingency": normalised.tolist(), "class_ids": list(range(1, 9))}


def rfe_analysis(xt, yt, names, config, prefix, outdir):
    # Feature selection: eliminate weak features; PCA instead extracts features.
    estimator = logistic(config["seed"])
    if config["rfe_estimator"] == "random_forest":
        estimator = RandomForestClassifier(n_estimators=config["rfe_rf_n_estimators"],
                                          class_weight="balanced", random_state=config["seed"],
                                          n_jobs=config["rfe_rf_n_jobs"])
    rfe = RFE(estimator, n_features_to_select=1, step=config["rfe_step"]).fit(xt, yt)
    order = np.argsort(rfe.ranking_, kind="stable")
    families = [next((f for f in FAMILIES if name.startswith(f)), "other") for name in names]
    rows = [{"feature": str(names[j]), "family": families[j], "rank": int(rfe.ranking_[j])}
            for j in order]
    csv_path = outdir / (prefix.removeprefix("dimred_") + "_rfe_ranking.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("feature", "family", "rank"))
        writer.writeheader()
        writer.writerows(rows)
    top = order[:20][::-1]
    colours = dict(zip((*FAMILIES, "other"), OKABE_ITO))
    fig, ax = plt.subplots(figsize=(width_inches(), 5.4), constrained_layout=True)
    ax.barh(names[top], len(names) - rfe.ranking_[top] + 1,
            color=[colours[families[j]] for j in top])
    ax.set(xlabel="RFE importance (n_features − rank + 1)", ylabel="Feature")
    present = list(dict.fromkeys(families[j] for j in top))
    ax.legend(handles=[Patch(color=colours[f], label=f) for f in present],
              loc="center left", bbox_to_anchor=(1, 0.5))
    save_fig(fig, prefix + "_rfe")
    summary = {}
    for family in dict.fromkeys(families):
        ranks = rfe.ranking_[np.asarray(families) == family]
        summary[family] = {"feature_count": len(ranks), "mean_rank": float(ranks.mean()),
                           "best_rank": int(ranks.min()),
                           "top20_count": sum(families[j] == family for j in order[:20])}
    return {"estimator": config["rfe_estimator"], "ranking_csv": str(csv_path),
            "ranking": rows, "family_summary": summary,
            "ranking_note": "Lower rank is better; step >1 gives tied elimination ranks"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", required=True, choices=("grid32", "sam1", "sam2"))
    parser.add_argument("--featset", required=True, choices=("hand", "sam2enc"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "dimred.yaml")
    parser.add_argument("--pca-only", action="store_true",
                        help="Only the PCA scree and curse-of-dimensionality curve ")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    set_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    tag = f"{args.scheme}_{args.featset}"
    path = CACHE_DIR / "features" / f"{tag}.npz"
    xt, xv, yt, yv, names, sampling = load_samples(path, config["per_class_cap"], rng)
    xt, xv, transform = preprocess(xt, xv, names)
    prefix = "dimred_" + tag
    outdir = RESULTS_DIR / "dimred"
    outdir.mkdir(parents=True, exist_ok=True)
    results = {"scheme": args.scheme, "featset": args.featset, "source": str(path),
               "config": config, "metric_level": "region", "test_used": False,
               "training_rule": "void_frac <= 0.5, purity >= 0.6, label in 1..8",
               "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                            "sklearn": sklearn.__version__},
               "feature_count": len(names), "sampling": sampling, "transform": transform}
    results["pca"] = pca_analysis(xt, xv, yt, yv, config["seed"], prefix)
    results["figures"] = [prefix + "_scree", prefix + "_curse"]
    if not args.pca_only:
        results["lda"] = lda_analysis(xt, xv, yt, yv, config, rng, prefix)
        results["kmeans"] = kmeans_analysis(xt, yt, config, prefix)
        results["rfe"] = rfe_analysis(xt, yt, names, config, prefix, outdir)
        results["figures"] += [prefix + suffix for suffix in
                               ("_lda", "_elbow", "_kmeans_contingency", "_rfe")]
    output = outdir / f"{tag}.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved region-level analysis: {output}")


if __name__ == "__main__":
    main()
