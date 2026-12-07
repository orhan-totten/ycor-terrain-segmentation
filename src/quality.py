"""Data-quality audit and camera error sources; descriptive data only."""

import csv
import json

import cv2
import numpy as np
from tqdm import tqdm

from .classes import RGB
from .config import RESULTS_DIR, SPLITS_DIR, ensure_output_dirs
from .data import load_cache, load_full_label, load_rgb
from .plotting import mask_legend, plt, save_fig, width_inches
from .split import find_runs, full_pixel_counts, validate_split


def write_csv(name, rows, fields):
    with (RESULTS_DIR / f"quality_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def boundary_neighbourhood(mask):
    """Pixels within Euclidean distance <=3 cache pixels of >=2 classes."""
    y, x = np.mgrid[-3:4, -3:4]
    disk = (x * x + y * y <= 9).astype(np.uint8)
    coverage = np.zeros(mask.shape, dtype=np.uint8)
    # Dilate classes separately so void strips between classes are included.
    for cls in range(1, 9):
        coverage += cv2.dilate((mask == cls).astype(np.uint8), disk)
    return coverage >= 2


def camera_outliers(iids, images, rows):
    """Noisy data: box plots and IQR flag outliers; no images are removed."""
    columns = ("brightness", "rms_contrast", "laplacian_variance")
    units = ("Mean grey (0-255)", "Grey std (0-255)", "Laplacian variance (grey units²)")
    flagged = [set() for _ in iids]
    fences = {}
    fig, axes = plt.subplots(3, 1, figsize=(width_inches(), 5))
    for ax, key, label in zip(axes, columns, units):
        values = np.array([row[key] for row in rows])
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        fences[key] = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
                       "lower": float(low), "upper": float(high)}
        for index in np.flatnonzero((values < low) | (values > high)):
            flagged[index].add(key)
        ax.boxplot(values, orientation="horizontal", whis=1.5)
        ax.set_xlabel(label)
        ax.set_yticks([])
    fig.tight_layout()
    save_fig(fig, "quality_boxplots")
    outliers = [{"iid": iid, "flags": ";".join(sorted(flags)),
                 **{key: rows[index][key] for key in columns}}
                for index, (iid, flags) in enumerate(zip(iids, flagged)) if flags]
    write_csv("outliers", outliers, ["iid", "flags", *columns])
    selected = [index for index, flags in enumerate(flagged) if flags][:12]
    fig, axes = plt.subplots(6, 2, figsize=(width_inches(), 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, selected):
        ax.imshow(images[index])
        short = {"brightness": "brightness", "rms_contrast": "contrast", "laplacian_variance": "blur"}
        ax.set_title(iids[index] + "\n" + ", ".join(short[key] for key in sorted(flagged[index])))
    if not selected:
        axes[0, 0].text(0.5, 0.5, "No IQR outliers", ha="center")
    fig.tight_layout()
    save_fig(fig, "review/quality_outliers_sheet")
    return {"fences": fences, "outlier_iids": [row["iid"] for row in outliers],
            "sheet_selection": "first up to 12 flagged images in iid order; all retained"}


def redundancy(iids, greys):
    """Redundant data: consecutive-frame mean absolute differences (MAD)."""
    run_ids = {iid: n for n, run in enumerate(find_runs(iids)) for iid in run}
    rows = []
    for index in range(1, len(iids)):
        kind = "within_run" if run_ids[iids[index - 1]] == run_ids[iids[index]] else "across_gap"
        # Signed arithmetic avoids uint8 wrap-around on subtraction.
        mad = np.abs(greys[index].astype(float) - greys[index - 1].astype(float)).mean()
        rows.append({"left_iid": iids[index - 1], "right_iid": iids[index],
                     "pair_type": kind, "grey_mad": float(mad)})
    write_csv("redundancy", rows, ["left_iid", "right_iid", "pair_type", "grey_mad"])
    fig, ax = plt.subplots(figsize=(width_inches(), 3.5))
    bins = np.linspace(0, 255, 52)
    summary = {}
    for kind in ("within_run", "across_gap"):
        values = [row["grey_mad"] for row in rows if row["pair_type"] == kind]
        if values:
            ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5,
                    label=f"{kind.replace('_', ' ')} (n={len(values)})")
        summary[kind] = {"pairs": len(values), "percentiles": dict(zip(
            ("0", "5", "25", "50", "75", "95", "100"),
            np.percentile(values, [0, 5, 25, 50, 75, 95, 100]).tolist())) if values else {}}
    ax.set_xlabel("Consecutive-image mean absolute grey difference (0-255)")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 130)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "quality_redundancy")
    return summary


def puddle_sheets(iids, split):
    """Inconsistent labels: show every full-resolution puddle occurrence.

    Full-resolution counts retain tiny puddles lost by nearest-neighbour cache
    resizing. These are inspection sheets; water vs leaf litter is judged by eye.
    """
    counts = full_pixel_counts(iids)
    membership = {iid: name for name, item in split["splits"].items() for iid in item["iids"]}
    selected = sorted(np.flatnonzero(counts[:, 4] > 0),
                      key=lambda index: (-counts[index, 4] / counts[index].sum(), iids[index]))
    rows = [{"iid": iids[index], "puddle_pixels": int(counts[index, 4]),
             "puddle_fraction": float(counts[index, 4] / counts[index].sum()),
             "split": membership[iids[index]]} for index in selected]
    write_csv("puddles", rows, ["iid", "puddle_pixels", "puddle_fraction", "split"])
    # Paginate after 12 pairs so every image remains legible and memory is bounded.
    for start in range(0, max(1, len(rows)), 12):
        page = rows[start:start + 12]
        fig, axes = plt.subplots(max(1, len(page)), 2, squeeze=False,
                                 figsize=(width_inches(), max(3, 1.9 * len(page) + 0.7)))
        for ax in axes.flat:
            ax.axis("off")
        if not page:
            axes[0, 0].text(0.5, 0.5, "No puddle images", ha="center")
        for pair, row in zip(axes, page):
            rgb = load_rgb(row["iid"])
            puddle = load_full_label(row["iid"]) == 4
            overlay = rgb.copy()
            overlay[puddle] = (0.55 * rgb[puddle] + 0.45 * RGB[4]).astype(np.uint8)
            pair[0].imshow(rgb)
            pair[1].imshow(overlay)
            pair[0].set_title(f"{row['iid']} | {row['split']} | {100 * row['puddle_fraction']:.3f}%")
            pair[1].set_title("Puddle-only overlay (45%)")
        mask_legend(fig, indices=[4])
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        suffix = "" if start == 0 else f"_{start // 12 + 1:02d}"
        save_fig(fig, "review/quality_puddle_sheet" + suffix)
    return {"images": len(rows), "resolution": "full-resolution labels and RGB",
            "order": "descending puddle fraction; 12 images per page"}


def main():
    ensure_output_dirs()
    iids, images, labels = load_cache()
    split = json.loads((SPLITS_DIR / "split_v1.json").read_text())
    validate_split(split, iids)
    height, width = labels.shape[1:]
    bands = np.array_split(np.arange(height), 10)
    band_void = np.zeros(10, dtype=np.int64)
    band_pixels = np.array([len(band) * width * len(iids) for band in bands])
    total_void = boundary_void = hood_void = other_void = 0
    rows, greys = [], []
    # Audit the bottom vehicle-hood region separately; rows remain in the data.
    bottom_start = int(np.ceil(0.85 * height))
    hood_region = np.arange(height)[:, None] >= bottom_start
    for iid, rgb, mask in tqdm(zip(iids, images, labels), total=len(iids),
                               desc="Data quality audit", disable=None):
        void = mask == 0
        near = boundary_neighbourhood(mask)
        void_count = int(void.sum())
        # Assign every missing label once: hood first, then boundary, then other.
        hood = void & hood_region
        boundary = void & ~hood_region & near
        other = void & ~hood_region & ~near
        hood_count = int(hood.sum())
        boundary_count = int(boundary.sum())
        other_count = int(other.sum())
        total_void += void_count
        hood_void += hood_count
        boundary_void += boundary_count
        other_void += other_count
        for index, band in enumerate(bands):
            band_void[index] += int(void[band].sum())
        # Camera error sources: lighting variation and motion blur proxies.
        # All grey statistics, including Laplacian variance, use HALF-RES cache,
        # not full-res rgb.jpg; blur values therefore depend on cache resolution.
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        greys.append(cv2.resize(grey, (64, 34), interpolation=cv2.INTER_AREA))
        rows.append({"iid": iid, "void_fraction": float(void.mean()),
                     "void_pixels": void_count, "void_vehicle_hood_pixels": hood_count,
                     "void_class_boundary_strip_pixels": boundary_count,
                     "void_other_pixels": other_count,
                     "brightness": float(grey.mean()), "rms_contrast": float(grey.std()),
                     "laplacian_variance": float(cv2.Laplacian(grey, cv2.CV_64F).var())})
    write_csv("images", rows, list(rows[0]))
    band_rows = [{"band": n + 1, "row_start": int(band[0]), "row_end_inclusive": int(band[-1]),
                  "void_pixels": int(band_void[n]), "pixels": int(band_pixels[n]),
                  "void_fraction": float(band_void[n] / band_pixels[n])}
                 for n, band in enumerate(bands)]
    write_csv("void_bands", band_rows, list(band_rows[0]))
    total_pixels = len(iids) * height * width
    missing = {"void_pixels": total_void, "void_fraction": ratio(total_void, total_pixels),
               "void_categories": {
                   name: {"pixels": count, "share": ratio(count, total_void)}
                   for name, count in (("vehicle hood region", hood_void),
                                       ("class-boundary strip", boundary_void),
                                       ("other void", other_void))},
               "category_order": ["vehicle hood region", "class-boundary strip", "other void"],
               "bottom_start_row": bottom_start,
               "hood_definition": "row >= 0.85 * image height (zero-based rows)",
               "boundary_definition": "at least two class-mask dilations (classes 1-8), radius-3 disk in cache pixels; hood excluded"}
    # Missing data: MCAR/MAR/MNAR are hypotheses, not identified by these
    # descriptive associations. Keep missing labels as void; do not impute them.
    # Exclusion from loss/metrics is the lecture's pairwise deletion analogue.
    fig, axes = plt.subplots(3, 1, figsize=(width_inches(), 9))
    axes[0].hist([row["void_fraction"] * 100 for row in rows], bins=25)
    axes[0].set_xlabel("Void per image (% of cache pixels)")
    axes[0].set_ylabel("Images")
    axes[1].plot(range(1, 11), 100 * band_void / band_pixels, marker="o")
    axes[1].set_xlabel("Image row band (top=1, bottom=10)")
    axes[1].set_ylabel("Void pixels (%)")
    axes[2].bar(["Vehicle hood\nregion", "Class-boundary\nstrip", "Other void"],
                [100 * (item["share"] or 0) for item in missing["void_categories"].values()])
    axes[2].set_ylabel("Share of all void pixels (%)")
    fig.tight_layout()
    save_fig(fig, "quality_void")
    summary = {"resolution_wh": [width, height], "images": len(iids),
               "missing_labels": missing,
               "missing_data_mechanisms": "MCAR/MAR/MNAR cannot be established by this descriptive audit alone",
               "outlier_policy": "flag only; keep all images; no label imputation",
               "camera_quality": camera_outliers(iids, images, rows),
               "redundancy": redundancy(iids, greys),
               "redundancy_resolution_wh": [64, 34],
               "puddle_review": puddle_sheets(iids, split),
               "test_usage": "Descriptive data-quality audit only; no prediction scoring"}
    (RESULTS_DIR / "quality_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved descriptive quality audit for {len(iids)} images")


if __name__ == "__main__":
    main()
