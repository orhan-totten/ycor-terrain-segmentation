"""Descriptive dataset statistics and figures; no prediction evaluation."""

import csv
import json
import cv2
import numpy as np

from .classes import NAMES, RGB, SHORT_NAMES
from .config import RESULTS_DIR, SEED, SPLITS_DIR, ensure_output_dirs
from .data import load_cache, pixel_mode
from .plotting import (CLASS_CMAP, CLASS_NORM, mask_legend, plt,
                       save_fig, width_inches)
from .split import full_pixel_counts, validate_split


def frequency_figure(pixel_counts, image_counts, n_images):
    fig, axes = plt.subplots(2, 1, figsize=(width_inches(), 7))
    values = [100 * pixel_counts / pixel_counts.sum(), 100 * image_counts / n_images]
    for ax, frequency, ylabel, decimals in zip(
            axes, values, ["Dataset pixels (%)", "Images containing class (%)"], [1, 0]):
        bars = ax.bar(range(9), frequency, color=RGB / 255, edgecolor="0.3")
        ax.bar_label(bars, labels=[f"{value:.{decimals}f}%" for value in frequency],
                     padding=3, fontsize=11)
        ax.margins(y=0.15)
        ax.set_xticks(range(9), SHORT_NAMES, rotation=40, ha="right")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "class_frequencies")


def training_samples(iids, counts, split):
    """Greedy class coverage: six train images, each from a different run."""
    run_ids = {iid: run["id"] for run in split["runs"] for iid in run["iids"]}
    train = set(split["splits"]["train"]["iids"])
    present = [set(np.flatnonzero(row[1:]) + 1) for row in counts]
    covered, used_runs, selected = set(), set(), []
    for _ in range(6):
        candidates = [index for index, iid in enumerate(iids)
                      if iid in train and run_ids[iid] not in used_runs]
        if not candidates:
            raise ValueError("Sample overlays require at least six training runs")
        # Lowest iid wins ties, including after every class has been covered.
        best = min(candidates, key=lambda index: (-len(present[index] - covered), iids[index]))
        selected.append(best)
        covered.update(present[best])
        used_runs.add(run_ids[iids[best]])
    return selected


def overlay_figure(iids, images, labels, indices):
    """Three rows of two RGB/overlay pairs, using the dataset class colours."""
    fig, axes = plt.subplots(3, 4, figsize=(width_inches(), 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for position, index in enumerate(indices):
        row, pair = divmod(position, 2)
        rgb, mask = images[index], labels[index]
        axes[row, 2 * pair].imshow(rgb)
        axes[row, 2 * pair + 1].imshow(
            (0.55 * rgb + 0.45 * RGB[mask]).astype(np.uint8))
        axes[row, 2 * pair].set_title(iids[index])
        axes[row, 2 * pair + 1].set_title("Overlay (45%)")
    mask_legend(fig)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.28,
                        hspace=0.3, wspace=0.05)
    save_fig(fig, "sample_overlays")


def spatial_figure(images, labels):
    total = np.zeros(images.shape[1:], dtype=np.float64)
    for image in images:
        total += image
    mean = (total / len(images)).round().astype(np.uint8)
    mode = pixel_mode(labels, range(len(labels)))
    fig, axes = plt.subplots(2, 1, figsize=(width_inches(), 7))
    axes[0].imshow(mean)
    axes[0].set_title("Mean RGB image (all images)")
    axes[1].imshow(mode, cmap=CLASS_CMAP, norm=CLASS_NORM, interpolation="nearest")
    axes[1].set_title("Per-pixel mode (all images; descriptive only)")
    for ax in axes:
        ax.axis("off")
    mask_legend(fig, indices=range(1, 9))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.18, hspace=0.12)
    save_fig(fig, "mean_and_mode")


def hsv_figure(images, labels):
    """Uniformly sample 4096 pixel locations per image, then cap each class.

    OpenCV uint8 HSV uses H=0..179 and S,V=0..255. Convert H to degrees,
    S,V to fractions. Hue is circular; this figure shows its raw coordinates.
    """
    rng = np.random.default_rng(SEED)
    samples = [[] for _ in range(9)]
    for image, mask in zip(images, labels):
        locations = rng.choice(mask.size, size=min(4096, mask.size), replace=False)
        pixels = image.reshape(-1, 3)[locations]
        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        hsv[:, 0] *= 2
        hsv[:, 1:] /= 255
        classes = mask.ravel()[locations]
        for cls in range(1, 9):
            samples[cls].append(hsv[classes == cls])
    selected = {}
    for cls in range(1, 9):
        values = np.concatenate(samples[cls])
        selected[cls] = values[rng.choice(len(values), size=min(12000, len(values)), replace=False)]
    fig, axes = plt.subplots(3, 1, figsize=(width_inches(), 9))
    hue_kept_counts = {str(cls): int((values[:, 1] >= 0.1).sum())
                       for cls, values in selected.items()}
    for dimension, (ax, ylabel) in enumerate(zip(
            axes, ["Hue (degrees; S >= 0.1)", "Saturation (0–1)", "Value (0–1)"])):
        # Hue is undefined for near-grey pixels; retain them in S and V plots.
        distributions = {cls: values[values[:, 1] >= 0.1, 0] if dimension == 0
                         else values[:, dimension] for cls, values in selected.items()}
        distributions = {cls: values for cls, values in distributions.items() if len(values)}
        parts = ax.violinplot(list(distributions.values()), positions=list(distributions),
                              showmedians=True, showextrema=False)
        for cls, body in zip(distributions, parts["bodies"]):
            body.set_facecolor(RGB[cls] / 255)
            body.set_edgecolor("0.25")
            body.set_alpha(0.85)
        parts["cmedians"].set_color("black")
        ax.set_xticks(range(1, 9), SHORT_NAMES[1:], rotation=40, ha="right")
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    save_fig(fig, "class_hsv")
    return {str(cls): len(values) for cls, values in selected.items()}, hue_kept_counts


def main():
    ensure_output_dirs()
    iids, images, labels = load_cache()
    split = json.loads((SPLITS_DIR / "split_v1.json").read_text())
    validate_split(split, iids)
    counts = full_pixel_counts(iids)
    indices = {iid: index for index, iid in enumerate(iids)}
    groups = {"all": list(range(len(iids)))}
    groups.update({name: [indices[iid] for iid in item["iids"]]
                   for name, item in split["splits"].items()})
    rows = []
    for name, selected in groups.items():
        pixels = counts[selected].sum(axis=0)
        presence = (counts[selected] > 0).sum(axis=0)
        for cls in range(9):
            rows.append({"split": name, "class_id": cls, "class_name": NAMES[cls],
                         "images": len(selected), "pixels": int(pixels[cls]),
                         "pixel_fraction": float(pixels[cls] / pixels.sum()),
                         "images_with_class": int(presence[cls]),
                         "image_fraction": float(presence[cls] / len(selected))})
    with (RESULTS_DIR / "dataset_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    frequency_figure(counts.sum(axis=0), (counts > 0).sum(axis=0), len(iids))
    selected = training_samples(iids, counts, split)
    overlay_figure(iids, images, labels, selected)
    spatial_figure(images, labels)
    sample_counts, hue_kept_counts = hsv_figure(images, labels)
    stats = {"image_count": len(iids), "full_resolution_wh": [1024, 544],
             "cache_resolution_wh": [512, 272], "seed": SEED,
             "statistics_resolution": "full-resolution labels",
             "figure_resolution": "half-resolution RGB and nearest-neighbour labels",
             "hsv_sampling": "4096 uniform locations/image; at most 12000/class; training classes only",
             "hsv_sample_counts": sample_counts,
             "hsv_hue_min_saturation": 0.1, "hsv_hue_kept_counts": hue_kept_counts,
             "sample_overlay_iids": [iids[index] for index in selected],
             "sample_overlay_selection": "train only; six different runs; greedy coverage of classes 1-8; lowest iid breaks ties",
             "classes": rows,
             "test_usage": "Descriptive label statistics only; no model evaluation"}
    (RESULTS_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"Saved full-resolution statistics for all {len(iids)} images and each split")


if __name__ == "__main__":
    main()
