"""Freeze a deterministic whole-run split; generate boundary review figures."""

import csv
import json
import argparse
import numpy as np
import yaml

from .config import ROOT, RESULTS_DIR, SPLITS_DIR, ensure_output_dirs
from .data import list_iids, load_full_label, load_rgb
from .plotting import plt, save_fig, width_inches


def find_runs(iids):
    """Contiguous iid numbers are session proxies, not verified sessions."""
    runs = []
    for iid in iids:
        if not runs or int(iid[3:]) != int(runs[-1][-1][3:]) + 1:
            runs.append([])
        runs[-1].append(iid)
    return runs


def full_pixel_counts(iids):
    """Count full-resolution GT pixels; used for split constraints and EDA."""
    from tqdm import tqdm
    return np.array([np.bincount(load_full_label(iid).ravel(), minlength=9)
                     for iid in tqdm(iids, desc="Full-resolution class counts", disable=None)])


def boundary_figures(runs):
    # One boundary per row: keep 11 pt text even on this long review sheet.
    fig, axes = plt.subplots(len(runs) - 1, 2,
                             figsize=(width_inches(), 1.65 * (len(runs) - 1)))
    for row, (left, right) in enumerate(zip(runs[:-1], runs[1:])):
        for column, iid in enumerate((left[-1], right[0])):
            axes[row, column].imshow(load_rgb(iid)[::8, ::8])
            axes[row, column].set_title(f"Run {row + column:02d}: {iid}")
            axes[row, column].axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.997, bottom=0.003, hspace=0.4)
    save_fig(fig, "review/run_boundaries")
    largest = max(runs, key=len)
    chosen = np.linspace(0, len(largest) - 1, 12, dtype=int)
    fig, axes = plt.subplots(6, 2, figsize=(width_inches(), 10))
    for ax, index in zip(axes.flat, chosen):
        iid = largest[index]
        ax.imshow(load_rgb(iid)[::4, ::4])
        ax.set_title(iid)
        ax.axis("off")
    fig.suptitle(f"Largest contiguous run: {len(largest)} images")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "review/largest_run_strip")


def assign_runs(runs, counts, iids, config):
    """Randomly assign whole runs and minimise squared image-fraction error.

    Partitioning keeps redundant data in whole contiguous runs. Val and
    test must meet image-presence minima; train must contain every class.
    The first best candidate wins ties; no model score enters the search.
    """
    index = {iid: n for n, iid in enumerate(iids)}
    run_counts = np.array([counts[[index[iid] for iid in run]].sum(axis=0)
                           for run in runs])
    run_presence = np.array([(counts[[index[iid] for iid in run]] > 0).sum(axis=0)
                             for run in runs])
    sizes = np.array([len(run) for run in runs])
    seed, trials = config["seed"], config["trials"]
    targets = np.asarray(config["target_fractions"], dtype=float)
    minima = np.array([config["min_class_images"][cls] for cls in range(1, 9)])
    if config["grouping"] != "whole_contiguous_runs":
        raise ValueError("Only whole_contiguous_runs is supported; no subdivision")
    if (targets.shape != (3,) or np.any(targets <= 0)
            or not np.isclose(targets.sum(), 1) or trials < 1 or np.any(minima < 1)):
        raise ValueError("Require three positive fractions summing to 1, positive trials and minima")
    rng = np.random.default_rng(seed)
    best, best_score = None, float("inf")
    closest, closest_deficit = None, float("inf")
    # Small batches keep 200,000 pure NumPy trials cheap and memory bounded.
    for start in range(0, trials, 4096):
        assignments = rng.choice(3, size=(min(4096, trials - start), len(runs)), p=targets)
        membership = np.stack([assignments == s for s in range(3)], axis=1).astype(np.int64)
        totals = membership @ sizes
        presence = membership @ run_presence[:, 1:]
        required = np.stack([np.ones(8, dtype=int), minima, minima])
        deficits = np.maximum(required - presence, 0).sum(axis=(1, 2))
        candidate = int(deficits.argmin())
        if deficits[candidate] < closest_deficit:
            closest_deficit = int(deficits[candidate])
            closest = presence[candidate].copy()
        feasible = (deficits == 0) & (totals > 0).all(axis=1)
        scores = np.square(totals / len(iids) - targets).sum(axis=1)
        scores[~feasible] = np.inf
        candidate = int(scores.argmin())
        if scores[candidate] < best_score:
            best, best_score = assignments[candidate].copy(), float(scores[candidate])
    if best is None:
        achieved = {name: {str(cls): int(closest[s, cls - 1]) for cls in range(1, 9)}
                    for s, name in enumerate(("train", "val", "test"))}
        raise RuntimeError(
            f"No feasible whole-run assignment found in {trials} trials. "
            f"Required val/test images per class: {config['min_class_images']}. "
            f"Best achievable counts found (smallest summed deficit={closest_deficit}): "
            f"{achieved}. Random search is not a proof of infeasibility; constraints were not relaxed.")
    result = {"version": 1, "seed": seed, "search_trials": trials,
              "target_fractions": targets.tolist(),
              # JSON object keys are strings; keep repeat-run comparisons stable.
              "config": {**config, "min_class_images": {
                  str(cls): value for cls, value in config["min_class_images"].items()}},
              "grouping": "contiguous iid numbers; whole runs, no subdivisions",
              "runs": [{"id": n, "iids": run, "size": len(run)}
                       for n, run in enumerate(runs)], "splits": {}}
    for s, name in enumerate(("train", "val", "test")):
        selected_runs = np.flatnonzero(best == s).tolist()
        selected_iids = [iid for n in selected_runs for iid in runs[n]]
        pixels = run_counts[best == s].sum(axis=0)
        result["splits"][name] = {
            "run_ids": selected_runs, "iids": selected_iids,
            "image_count": len(selected_iids), "fraction": len(selected_iids) / len(iids),
            "class_pixel_counts": pixels.tolist(),
            "class_image_counts": run_presence[best == s].sum(axis=0).tolist(),
            "class_presence": {str(cls): bool(pixels[cls] > 0) for cls in range(1, 9)}}
    return result


def validate_split(split, iids):
    """Check complete, disjoint image and run membership plus class coverage."""
    assigned = [iid for item in split["splits"].values() for iid in item["iids"]]
    assert len(assigned) == len(set(assigned)) == len(iids)
    assert set(assigned) == set(iids)
    assigned_runs = [r for item in split["splits"].values() for r in item["run_ids"]]
    assert sorted(assigned_runs) == list(range(len(split["runs"])))
    for name, item in split["splits"].items():
        assert all(item["class_presence"].values())
        if name in ("val", "test") and "config" in split:
            for cls, minimum in split["config"]["min_class_images"].items():
                assert item["class_image_counts"][int(cls)] >= minimum
        assert item["iids"] == [iid for n in item["run_ids"]
                                for iid in split["runs"][n]["iids"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "split_v1.yaml"))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["min_class_images"] = {int(cls): int(value)
                                  for cls, value in config["min_class_images"].items()}
    ensure_output_dirs()
    iids = list_iids()
    runs = find_runs(iids)
    counts = full_pixel_counts(iids)
    result = assign_runs(runs, counts, iids, config)
    validate_split(result, iids)
    path = SPLITS_DIR / "split_v1.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise RuntimeError("Frozen split differs from splits/split_v1.json; refusing to overwrite it")
    path.write_text(json.dumps(result, indent=2) + "\n")
    with (RESULTS_DIR / "split_summary.csv").open("w", newline="") as handle:
        fields = (["split", "images", "fraction", "runs"]
                  + [f"class_{c}_pixels" for c in range(9)]
                  + [f"class_{c}_images" for c in range(9)])
        writer = csv.writer(handle)
        writer.writerow(fields)
        for name, item in result["splits"].items():
            writer.writerow([name, item["image_count"], item["fraction"], len(item["run_ids"]),
                             *item["class_pixel_counts"], *item["class_image_counts"]])
    print(f"Contiguous runs: {len(runs)} (expected: 44)")
    print("Run sizes:", [len(run) for run in runs])
    print((RESULTS_DIR / "split_summary.csv").read_text())
    boundary_figures(runs)


if __name__ == "__main__":
    main()
