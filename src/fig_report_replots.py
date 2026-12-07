"""Report figures re-plotted at print size, plus the leakage figure, from saved CSVs only.

Usage: ``python -m src.fig_report_replots``. Writes:
  class_frequencies   two horizontal-bar panels (all 1,076 images)
  quality_redundancy  consecutive-frame grey difference with labelled medians
  leakage_check       session vs random split, mean +/- std of 3 seeds
"""

import csv
import json
import statistics

import numpy as np

from .classes import RGB, SHORT_NAMES
from .config import RESULTS_DIR
from .plotting import FULL_WIDTH, HALF_WIDTH, plt, report_style, save_fig


def read(path):
    with open(path, encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def percent_label(value):
    """1 d.p., or 2 d.p. under 1%."""
    return f"{value:.2f}" if value < 1 else f"{value:.1f}"


def class_frequencies():
    rows = {int(r["class_id"]): r for r in read(RESULTS_DIR / "dataset_stats.csv")
            if r["split"] == "all"}
    classes = list(range(9))
    panels = (("pixel_fraction", "Pixels (%)"), ("image_fraction", "Images containing class (%)"))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.6), sharey=True, layout="constrained")
    for ax, (key, label) in zip(axes, panels):
        values = [100 * float(rows[c][key]) for c in classes]
        bars = ax.barh(classes, values, color=RGB[classes] / 255, edgecolor="black", lw=0.6)
        ax.bar_label(bars, [percent_label(v) for v in values], padding=3, fontsize=11)
        ax.set_xlabel(label)
        ax.set_xlim(0, min(max(values) * 1.32, 125))  # room for the value labels
        if key == "image_fraction":
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(classes, SHORT_NAMES)
    axes[0].invert_yaxis()
    save_fig(fig, "class_frequencies")


def quality_redundancy():
    rows = read(RESULTS_DIR / "quality_redundancy.csv")
    summary = json.loads((RESULTS_DIR / "quality_summary.json").read_text())["redundancy"]
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 3.4), layout="constrained")
    bins = np.linspace(0, 255, 52)
    # Medians (dashed) are given in the legend, so no label sits on the bars.
    for kind, label, colour in (("within_run", "Within a run", "tab:blue"),
                                ("across_gap", "Across a run boundary", "tab:orange")):
        values = [float(r["grey_mad"]) for r in rows if r["pair_type"] == kind]
        median = summary[kind]["percentiles"]["50"]
        # Density x 100 = percentage of pairs per grey level (avoids a 1e-2 offset label).
        ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)) / np.diff(bins)[0],
                histtype="step", lw=1.6, color=colour,
                label=f"{label}, n = {len(values)}")
        ax.axvline(median, color=colour, linestyle="--", lw=1.2,
                   label=f"Median {median:.1f}")
    ax.set(xlabel="Grey-level difference between\nconsecutive frames (0-255)",
           ylabel="Pairs (% per grey level)", xlim=(0, 130))
    fig.legend(loc="outside upper center", ncol=1, handlelength=1.6)
    save_fig(fig, "quality_redundancy")


def leakage_check():
    rows = read(RESULTS_DIR / "leakage_check.csv")
    pipelines = (("grid32_hand_rf", "grid32 +\nhand (RF)"),
                 ("sam1_sam2enc_svc_balanced", "SAM 1 +\nSAM 2.1\nfeatures (SVC)"))
    metrics = (("val_miou", "VAL mIoU"), ("val_unsafe_fraction", "VAL unsafe\nfraction"))
    fig, axes = plt.subplots(2, 1, figsize=(HALF_WIDTH, 4.6), sharex=True, layout="constrained")
    x = np.arange(len(pipelines))
    for ax, (key, label) in zip(axes, metrics):
        for offset, (split, name, colour) in zip((-0.18, 0.18), (
                ("session", "Session split", "tab:blue"),
                ("random", "Random split", "tab:red"))):
            values = [[float(r[key]) for r in rows if r["pipeline"] == p and r["split"] == split]
                      for p, _ in pipelines]
            ax.bar(x + offset, [statistics.mean(v) for v in values], width=0.36,
                   yerr=[statistics.stdev(v) for v in values], capsize=3, color=colour,
                   label=name)
        ax.set_xticks(x, [name for _, name in pipelines])
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 0.6)
    axes[1].set_ylim(0, 0.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
               handlelength=1.2, columnspacing=1.0)
    save_fig(fig, "leakage_check")


def main():
    report_style()
    class_frequencies()
    quality_redundancy()
    leakage_check()


if __name__ == "__main__":
    main()
