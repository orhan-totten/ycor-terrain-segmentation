"""Test-set figures from the cached test predictions (no re-scoring).

Usage:
    python -m src.test_figures --figure costmaps     # cost maps (results/test_protocol.md, section 8)
    python -m src.test_figures --figure uncertainty  # entropy, reliability, ECE
    python -m src.test_figures --figure errors       # worst images, IoU vs frequency

CNN predictions come from the test probability cache written by the test run
(CACHE_DIR/probs/<run>/test); classical predictions from the same checkpoints.
Figures are drawn at printed width (6.5 in) with 11 pt text, PDF + 300 dpi PNG.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import joblib
import numpy as np

from .classes import NAMES, REWARDS, RGB, SHORT_NAMES
from .config import CACHE_DIR, RESULTS_DIR
from .data import load_full_label, load_rgb
from .evaluate import confusion_matrix, metrics_from_confusion
from .plotting import CLASS_CMAP, CLASS_NORM, FULL_WIDTH, plt, report_style, save_fig
from .region_eval import regions_to_pixels
from .regions import load_region_map

FULL = (1024, 544)
TEST = RESULTS_DIR / "test"
SELECTIONS = json.loads((TEST / "selections.json").read_text())
TL = SELECTIONS["median_tl_run"]  # seg_mnv2_tl_s42, chosen by VAL before test


def style():
    report_style()


def cnn_probabilities(run, iid):
    """Full-res probabilities over classes 1..8 (void column dropped, renormalised).

    Same bilinear upsampling as predict_seg; argmax + 1 gives its labels.
    """
    half = np.load(CACHE_DIR / "probs" / run / "test" / f"{iid}.npy").astype(np.float32)
    full = cv2.resize(half, FULL, interpolation=cv2.INTER_LINEAR)[..., 1:]
    return full / full.sum(axis=-1, keepdims=True)


def cnn_labels(run, iid):
    return (cnn_probabilities(run, iid).argmax(axis=-1) + 1).astype(np.uint8)


_classical = {}


def classical_labels(name, iid):
    """Rule-pick classifier for a 2x2 cell, painted back to full resolution."""
    from .classical import load_features
    if name not in _classical:
        scheme, featset = name.split("_")
        _classical[name] = (scheme, joblib.load(Path(r"C:\ml\me52042\checkpoints\classical")
                                               / f"{name}.joblib"),
                            load_features(scheme, featset)[0])
    scheme, model, data = _classical[name]
    rows = np.flatnonzero(data["iid"] == iid)
    rows = rows[np.argsort(data["region_id"][rows])]
    half = regions_to_pixels(load_region_map(scheme, iid),
                             model.predict(data["X"][rows]).astype(np.uint8))
    return cv2.resize(half, FULL, interpolation=cv2.INTER_NEAREST)


def show_labels(ax, labels, title):
    ax.imshow(labels, cmap=CLASS_CMAP, norm=CLASS_NORM, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def class_legend(fig, indices=range(9), ncol=5):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=RGB[i] / 255, edgecolor="0.4", label=SHORT_NAMES[i])
               for i in indices]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False)


# ---------------------------------- cost maps ----------------------------------

COSTMAP_FIGURES = {
    # file name: (classical checkpoint, row label for its prediction, for its cost)
    "test_costmaps": ("grid32_sam2enc", "grid32 +\nSAM 2.1\nfeatures\n(SVM)",
                      "Cost:\ngrid32 +\nSAM 2.1"),
    "test_costmaps_sam1": ("sam1_sam2enc", "SAM 1 +\nSAM 2.1\nfeatures\n(SVM)",
                           "Cost:\nSAM 1 +\nSAM 2.1"),
}


def costmaps():
    """Test protocol section 8: images at the 10th/50th/90th percentile of TL per-image mIoU.

    Headline pair (6 Dec): grid32 + SAM 2.1 features against the U-Net (seed 42),
    in test_costmaps; the SAM 1 + SAM 2.1 version is kept as test_costmaps_sam1
    for the appendix. Same three pre-registered images in both. Classical
    predictions were not saved per pixel, so they are regenerated for plotting
    only from the stored classifier and cached features (classical_labels); no
    metric is recomputed.
    """
    picks = SELECTIONS["cost_map_images"]
    for filename, (classical, label, cost_label) in COSTMAP_FIGURES.items():
        _costmap_figure(picks, filename, classical, label, cost_label)
    return {p: picks[p]["iid"] for p in picks}


def _costmap_figure(picks, filename, classical, label, cost_label):
    # Columns = the three images; rows = what is shown. Printed at full width, 11 pt.
    row_names = ("RGB", "Ground\ntruth", "Cost:\nground\ntruth", label,
                 "U-Net\n(transfer\nlearning),\nseed 42", cost_label, "Cost:\nU-Net")
    fig, axes = plt.subplots(7, 3, figsize=(FULL_WIDTH, 6.7),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    cost_cmap = plt.get_cmap("magma").with_extremes(bad="0.75")
    for column, percentile in enumerate(("10", "50", "90")):
        iid = picks[percentile]["iid"]
        target = load_full_label(iid)
        cnn = cnn_labels(TL, iid)
        other = classical_labels(classical, iid)
        # Ground-truth cost with the same rule (cost = 1 - reward); void has no label,
        # so it is shown grey rather than given a cost.
        gt_cost = np.where(target > 0, 1 - REWARDS[target], np.nan)
        axes[0, column].imshow(load_rgb(iid))
        axes[0, column].set_title(f"P{percentile}: {iid}")
        for row, labels in ((1, target), (3, other), (4, cnn)):
            axes[row, column].imshow(labels, cmap=CLASS_CMAP, norm=CLASS_NORM,
                                     interpolation="nearest")
        for row, cost in ((2, gt_cost), (5, 1 - REWARDS[other]), (6, 1 - REWARDS[cnn])):
            image = axes[row, column].imshow(cost, vmin=0, vmax=1, cmap=cost_cmap,
                                             interpolation="nearest")
    for row, name in enumerate(row_names):
        axes[row, 0].set_ylabel(name, rotation=0, ha="right", va="center", labelpad=6)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(left=0.16, right=0.83, top=0.955, bottom=0.1)
    fig.colorbar(image, cax=fig.add_axes([0.85, 0.3, 0.022, 0.4]),
                 label="Cost (0 = preferred, 1 = avoid;\ngrey = void, no label)")
    class_legend(fig, range(1, 9), ncol=4)
    save_fig(fig, filename)


# ---------------------------- uncertainty and ECE ----------------------------

def uncertainty(n_bins=15):
    """Reliability over all labelled TEST pixels (void GT ignored), every CNN run.

    Confidence = probability of the predicted class (classes 1..8 renormalised).
    ECE = sum over bins of (pixel share) x |accuracy - mean confidence|.
    """
    iids = sorted(json.loads((TEST / f"{TL}_test.json").read_text())["per_image_confusions"])
    runs = [f"seg_mnv2_{kind}_s{s}" for kind in ("tl", "scratch") for s in (42, 43, 44)]
    edges = np.linspace(0, 1, n_bins + 1)
    results = {}
    for run in runs:
        count, correct, confidence = (np.zeros(n_bins) for _ in range(3))
        for iid in iids:
            probs = cnn_probabilities(run, iid)
            target = load_full_label(iid)
            keep = target > 0
            conf = probs.max(axis=-1)[keep]
            right = (probs.argmax(axis=-1) + 1)[keep] == target[keep]
            bins = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
            count += np.bincount(bins, minlength=n_bins)
            correct += np.bincount(bins, weights=right, minlength=n_bins)
            confidence += np.bincount(bins, weights=conf, minlength=n_bins)
        filled = count > 0
        accuracy = np.divide(correct, count, out=np.full(n_bins, np.nan), where=filled)
        mean_conf = np.divide(confidence, count, out=np.full(n_bins, np.nan), where=filled)
        ece = float(np.nansum(count / count.sum() * np.abs(accuracy - mean_conf)))
        results[run] = {"ece": ece, "bin_edges": edges.tolist(),
                        "bin_pixels": count.tolist(),
                        "bin_accuracy": [None if np.isnan(v) else float(v) for v in accuracy],
                        "bin_confidence": [None if np.isnan(v) else float(v) for v in mean_conf],
                        "pixel_accuracy": float(correct.sum() / count.sum()),
                        "mean_confidence": float(confidence.sum() / count.sum())}
        print(run, "ECE", round(ece, 4), flush=True)
    (TEST / "calibration.json").write_text(json.dumps(results, indent=2) + "\n")

    # Reliability diagram: median seeds of TL and scratch.
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    centres = (edges[:-1] + edges[1:]) / 2
    ax.plot([0, 1], [0, 1], "--", color="0.5", lw=1, label="Perfect calibration")
    for run, label, marker in ((TL, "MobileNetV2 TL", "o"),
                               (SELECTIONS["median_scratch_run"], "MobileNetV2 scratch", "s")):
        r = results[run]
        ax.plot(centres, np.array(r["bin_accuracy"], dtype=float), marker=marker,
                label=f"{label} (ECE {r['ece']:.3f})")
        hist.bar(centres + (-0.012 if marker == "o" else 0.012),
                 np.array(r["bin_pixels"]) / sum(r["bin_pixels"]), width=0.024, label=label)
    ax.set(ylabel="Pixel accuracy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    hist.set(xlabel="Predicted-class probability (confidence)", ylabel="Pixel share")
    save_fig(fig, "test_reliability")

    # Entropy maps for the three cost-map images (median TL seed).
    picks = SELECTIONS["cost_map_images"]
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 3.9), gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    for row, percentile in enumerate(("10", "50", "90")):
        iid = picks[percentile]["iid"]
        probs = cnn_probabilities(TL, iid)
        entropy = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(axis=-1) / np.log(8)
        axes[row, 0].imshow(load_rgb(iid))
        axes[row, 0].set_title(f"RGB, P{percentile} ({iid})")
        show_labels(axes[row, 1], (probs.argmax(axis=-1) + 1).astype(np.uint8),
                    "MobileNetV2 TL prediction")
        image = axes[row, 2].imshow(entropy, vmin=0, vmax=1, cmap="viridis")
        axes[row, 2].set_title("Normalised entropy")
        for ax in axes[row]:
            ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.88, top=0.94, bottom=0.03)
    fig.colorbar(image, cax=fig.add_axes([0.9, 0.08, 0.015, 0.8]),
                 label="Entropy / log 8 (0 = certain)")
    save_fig(fig, "test_entropy")
    return {run: round(r["ece"], 4) for run, r in results.items()}


# -------------------------------- error analysis --------------------------------

def errors(n_worst=6):
    """Worst test images for the median TL seed, and per-class IoU vs frequency."""
    tl = json.loads((TEST / f"{TL}_test.json").read_text())
    scores = sorted((metrics_from_confusion(np.asarray(cm))["miou"], iid)
                    for iid, cm in tl["per_image_confusions"].items())
    worst = scores[:n_worst]
    fig, axes = plt.subplots(n_worst, 3, figsize=(6.5, 7.6),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.3})
    for row, (score, iid) in enumerate(worst):
        rgb, target, labels = load_rgb(iid), load_full_label(iid), cnn_labels(TL, iid)
        wrong = (labels != target) & (target > 0)
        overlay = rgb.copy()
        # Cyan is not a class colour, so errors cannot be mistaken for a class.
        overlay[wrong] = (0.45 * overlay[wrong] + 0.55 * np.array([0, 255, 255])).astype(np.uint8)
        axes[row, 0].imshow(overlay)
        axes[row, 0].set_title(f"{iid}, mIoU {score:.2f}", fontsize=9.5)  # errors: cyan
        axes[row, 0].axis("off")
        show_labels(axes[row, 1], target, "Ground truth")
        show_labels(axes[row, 2], labels, "MobileNetV2 TL")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.09)
    class_legend(fig, range(9), ncol=5)
    save_fig(fig, "test_worst_images")

    # Per-class IoU vs TRAIN pixel frequency (log x).
    with open(RESULTS_DIR / "dataset_stats.csv", encoding="utf-8") as stream:
        stats = {int(r["class_id"]): float(r["pixel_fraction"])
                 for r in csv.DictReader(stream) if r["split"] == "train"}
    with open(TEST / "summary.csv", encoding="utf-8") as stream:
        summary = {r["model"]: r for r in csv.DictReader(stream)}
    frequency = np.array([stats[c] for c in range(1, 9)])
    series = (("MobileNetV2 TL (3-seed mean)", [f"seg_mnv2_tl_s{s}" for s in (42, 43, 44)], "o"),
              ("MobileNetV2 scratch (3-seed mean)", [f"seg_mnv2_scratch_s{s}" for s in (42, 43, 44)], "s"),
              ("SAM 1 + SAM2enc", ["sam1_sam2enc"], "^"),
              ("grid32 + SAM2enc", ["grid32_sam2enc"], "D"),
              ("grid32 + hand", ["grid32_hand"], "v"))
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    rows = []
    for label, models, marker in series:
        iou = np.mean([[float(summary[m][f"test_iou_{c}"]) for c in range(1, 9)]
                       for m in models], axis=0)
        ax.scatter(100 * frequency, iou, marker=marker, s=40, label=label, alpha=0.85)
        rows += [{"series": label, "class": SHORT_NAMES[c], "train_pixel_pct": 100 * frequency[c - 1],
                  "test_iou": iou[c - 1]} for c in range(1, 9)]
    ax.set_xscale("log")
    ax.set(xlabel="Class share of all TRAIN pixels (%), log scale", ylabel="Test IoU",
           ylim=(0, 1))
    # Class names on a top axis; classes within 20% of each other share a tick.
    ticks, names = [], []
    for c in sorted(range(1, 9), key=lambda c: frequency[c - 1]):
        value = 100 * frequency[c - 1]
        if ticks and value / ticks[-1] < 1.2:
            names[-1] += " / " + SHORT_NAMES[c]
        else:
            ticks.append(value)
            names.append(SHORT_NAMES[c])
    top = ax.secondary_xaxis("top")
    top.set_xticks(ticks, names, rotation=45, ha="left", fontsize=9.5)
    top.minorticks_off()
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    save_fig(fig, "test_iou_vs_frequency")
    with open(TEST / "iou_vs_frequency.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    worst_rows = [{"iid": iid, "miou": s,
                   "iou": metrics_from_confusion(np.asarray(tl["per_image_confusions"][iid]))["iou"]}
                  for s, iid in worst]
    (TEST / "worst_images.json").write_text(json.dumps(worst_rows, indent=2) + "\n")
    return worst_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", required=True, choices=("costmaps", "uncertainty", "errors"))
    style()
    result = {"costmaps": costmaps, "uncertainty": uncertainty,
              "errors": errors}[parser.parse_args().figure]()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
