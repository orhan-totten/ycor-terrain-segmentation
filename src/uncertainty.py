"""Posterior uncertainty, calibration and optional camera-frame fusion."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import CACHE_DIR, HALF_SIZE, RESULTS_DIR, SEED, set_seed
from .data import load_cache
from .evaluate import confusion_matrix, metrics_from_confusion
from .regions import load_split
from . import plotting


def load_probabilities(run, split, iid):
    """Interpret softmax as P(class | pixel), conditional on non-void classes."""
    path = CACHE_DIR / "probs" / run / split / f"{iid}.npy"
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (HALF_SIZE[1], HALF_SIZE[0], 9)
    if raw.shape != expected:
        raise ValueError(f"{path}: expected {expected}, got {raw.shape}")
    # Channel 0 is deliberately ignored, including during validation.
    probs = np.array(raw[..., 1:9], dtype=np.float32)
    total = probs.sum(axis=-1, keepdims=True)
    if (not np.isfinite(probs).all() or np.any(probs < 0)
            or np.any(total <= 0)):
        raise ValueError(f"Invalid non-void probabilities: {path}")
    return probs / total


def entropy_map(probs):
    """Natural-log entropy divided by log(8); zero probabilities add zero."""
    return np.clip(-np.sum(probs * np.log(np.maximum(probs, 1e-30)), axis=-1)
                   / np.log(8), 0, 1)


def calibration_bins(confidence, correct, n_bins=15):
    """Equal-width reliability bins, with confidence 1 in the final bin."""
    indices = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(indices, minlength=n_bins)
    confidence_sum = np.bincount(indices, weights=confidence, minlength=n_bins)
    correct_sum = np.bincount(indices, weights=correct, minlength=n_bins)
    return counts, confidence_sum, correct_sum


def calibration_summary(counts, confidence_sum, correct_sum):
    rows, gaps = [], []
    total = int(counts.sum())
    for index, count in enumerate(counts):
        confidence = float(confidence_sum[index] / count) if count else None
        accuracy = float(correct_sum[index] / count) if count else None
        gap = abs(accuracy - confidence) if count else 0.0
        gaps.append(gap)
        rows.append(dict(bin=index + 1, lower=index / len(counts),
                         upper=(index + 1) / len(counts), count=int(count),
                         confidence=confidence, accuracy=accuracy))
    return dict(labelled_pixels=total, bins=rows,
                ece=float(np.dot(counts, gaps) / total) if total else None,
                maximum_calibration_error=max(gaps) if total else None)


def entropy_error_bins(entropies, errors, n_bins=10):
    """Exact equal-count bins; stable ties follow image then pixel order."""
    order = np.argsort(entropies, kind="stable")
    rows = []
    for index, group in enumerate(np.array_split(order, n_bins)):
        values = entropies[group]
        rows.append(dict(bin=index + 1, count=int(group.size),
                         entropy_min=float(values.min()) if group.size else None,
                         entropy_max=float(values.max()) if group.size else None,
                         mean_entropy=float(values.mean()) if group.size else None,
                         error_rate=float(errors[group].mean()) if group.size else None))
    return rows


def split_context(split, final_test=False):
    """Guard TEST before reading the frozen membership or any cached labels."""
    if split == "test" and not final_test:
        raise ValueError("Scoring test requires --final-test")
    membership = load_split()
    iids = sorted(iid for iid, (name, _) in membership.items() if name == split)
    if not iids:
        raise ValueError(f"No images in split {split}")
    return iids, membership


def consecutive_runs(iids, membership):
    """Never fuse across a missing iid, split boundary, or session boundary."""
    groups = []
    for iid in sorted(iids):
        if (not groups or membership[iid][1] != membership[groups[-1][-1]][1]
                or int(iid[3:]) != int(groups[-1][-1][3:]) + 1):
            groups.append([])
        groups[-1].append(iid)
    return groups


def fusion_metrics(run, split, iids, membership, labels, lookup, k, final_test=False):
    """Geometric-mean posterior fusion, scored at half resolution only.

    Sequential Bayesian updating motivates log-space combination. This
    averages log-probabilities, rather than implementing the paper's running
    log-odds grid update. Ego-motion is ignored: odometry or SLAM would align
    frames and address the resulting smearing. Centred windows use future data.
    """
    if split == "test" and not final_test:
        raise ValueError("Scoring test requires --final-test")
    if k < 1 or k % 2 != 1:
        raise ValueError("A centred fusion window must be a positive odd integer")
    single = np.zeros((9, 9), dtype=np.int64)
    fused = np.zeros_like(single)
    radius = k // 2
    for group in consecutive_runs(iids, membership):
        # Retain only the current window, not a whole session of probability maps.
        window = {}
        running = np.zeros((HALF_SIZE[1], HALF_SIZE[0], 8), dtype=np.float64)
        for position, iid in enumerate(tqdm(group, desc="Temporal fusion", disable=None)):
            wanted = set(group[max(0, position-radius):position+radius+1])
            for old in list(window):
                if old not in wanted:
                    running -= window.pop(old)
            for new in sorted(wanted):
                if new not in window:
                    window[new] = np.log(np.maximum(load_probabilities(run, split, new), 1e-30))
                    running += window[new]
            target = labels[lookup[iid]]
            single_prediction = (window[iid].argmax(axis=-1) + 1).astype(np.uint8)
            # Division by window length and softmax do not change argmax.
            fused_prediction = (running.argmax(axis=-1) + 1).astype(np.uint8)
            single += confusion_matrix(target, single_prediction)
            fused += confusion_matrix(target, fused_prediction)
    single_score = metrics_from_confusion(single)
    fused_score = metrics_from_confusion(fused)
    difference = (fused_score["miou"] - single_score["miou"]
                  if single_score["miou"] is not None else None)
    return dict(window=k, resolution="half (272,512)",
                edge_policy="truncate at contiguous-run boundaries",
                method="mean log-probability (geometric mean)",
                limitation="No motion compensation; ego-motion ignored. SLAM would align frames; centred windows are non-causal.",
                single_frame=single_score, fused=fused_score, miou_change=difference)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def add_common_arguments(parser):
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)


def validate_arguments(parser, args):
    if args.split == "test" and not args.final_test:
        parser.error("--split test requires --final-test")
    if (not args.run or args.run in (".", "..") or "/" in args.run
            or "\\" in args.run or ":" in args.run or Path(args.run).name != args.run):
        parser.error("--run must be a single directory name")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--fusion", type=int, metavar="K")
    args = parser.parse_args()
    validate_arguments(parser, args)
    if args.fusion is not None and (args.fusion < 1 or args.fusion % 2 != 1):
        parser.error("--fusion requires a positive odd integer for a centred window")
    set_seed(args.seed)
    iids, membership = split_context(args.split, args.final_test)
    cache_iids, _, labels = load_cache()
    lookup = {iid: index for index, iid in enumerate(cache_iids)}
    entropies, errors = [], []
    totals = [np.zeros(15, dtype=np.int64), np.zeros(15), np.zeros(15)]
    for iid in tqdm(iids, desc="Uncertainty", disable=None):
        probs = load_probabilities(args.run, args.split, iid)
        target = labels[lookup[iid]]
        keep = target != 0
        correct = (probs.argmax(axis=-1) + 1 == target)[keep]
        entropies.append(entropy_map(probs)[keep])
        errors.append(~correct)
        for total, part in zip(totals, calibration_bins(probs.max(axis=-1)[keep], correct)):
            total += part
    rows = entropy_error_bins(np.concatenate(entropies), np.concatenate(errors))
    summary = calibration_summary(*totals)
    summary.update(run=args.run, split=args.split, resolution="half (272,512)", seed=args.seed)
    output = RESULTS_DIR / "uncertainty"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"uncertainty_{args.run}"
    with (output / f"{stem}_{args.split}_entropy_error.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / f"{stem}_{args.split}_reliability.json", summary)
    fig, ax = plotting.plt.subplots(figsize=(plotting.width_inches(), 3.5))
    nonempty = [row for row in rows if row["count"]]
    ax.plot([row["mean_entropy"] for row in nonempty],
            [row["error_rate"] for row in nonempty], "o-")
    ax.set(xlabel="Normalised entropy (nats / log 8)", ylabel="Pixel error rate",
           xlim=(0, 1), ylim=(0, 1), title=f"{args.run}: {args.split} (equal-count bins)")
    fig.tight_layout()
    plotting.save_fig(fig, f"{stem}_entropy_error")
    fig, (ax, counts_ax) = plotting.plt.subplots(2, 1, sharex=True,
                                               figsize=(plotting.width_inches(), 5))
    bins = summary["bins"]
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="Perfect calibration")
    present = [row for row in bins if row["count"]]
    ax.plot([row["confidence"] for row in present], [row["accuracy"] for row in present], "o-", label="Model")
    ax.set(ylabel="Accuracy", ylim=(0, 1), title=f"{args.run}: {args.split}")
    ax.legend()
    counts_ax.bar([(row["lower"] + row["upper"]) / 2 for row in bins],
                  [row["count"] for row in bins], width=1/15)
    counts_ax.set(xlabel="Maximum class probability", ylabel="Bin count (pixels)", xlim=(0, 1))
    fig.tight_layout()
    plotting.save_fig(fig, f"{stem}_reliability")
    if args.fusion is not None:
        result = fusion_metrics(args.run, args.split, iids, membership, labels, lookup,
                                args.fusion, final_test=args.final_test)
        result.update(run=args.run, split=args.split, seed=args.seed)
        write_json(output / f"{stem}_{args.split}_fusion{args.fusion}.json", result)
    print(f"Saved uncertainty outputs to {output}; ECE={summary['ece']}")


if __name__ == "__main__":
    main()
