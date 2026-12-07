"""Test mIoU against end-to-end time per frame.

Usage: python -m src.fig_latency   (after src.latency_e2e)

Points at the median time; whiskers to the 95th percentile. U-Net accuracy is
the mean of three seeds, latency that of the median seed.
"""

import csv
import statistics

from .config import RESULTS_DIR
from .plotting import plt, save_fig

LABELS = {
    "mode_baseline": "Mode baseline",
    "grid32_hand": "grid32 + hand",
    "grid32_sam2enc": "grid32 + SAM2enc",
    "sam1_hand": "SAM 1 + hand",
    "sam1_sam2enc": "SAM 1 + SAM2enc",
    "seg_mnv2_tl_s42": "MobileNetV2 TL",
    "seg_mnv2_scratch_s42": "MobileNetV2 scratch",
}
PAPER = (21.0, 0.4854)  # dark-fcn, Maturana et al. 2018, Table 2 and Sec. 5
# Label placement (offset in points, horizontal and vertical alignment), set by hand
# so that no two labels overlap.
OFFSETS = {
    "mode_baseline": (6, 4, "left", "bottom"),
    "grid32_hand": (6, -4, "left", "top"),
    "grid32_sam2enc": (6, 4, "left", "bottom"),
    "sam1_hand": (-6, -4, "right", "top"),
    "sam1_sam2enc": (-6, 4, "right", "bottom"),
    "seg_mnv2_tl_s42": (8, -4, "left", "top"),
    "seg_mnv2_scratch_s42": (8, -14, "left", "top"),
}


def read(path):
    with open(path, encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def accuracy(test_rows, name):
    """Test mIoU; for a CNN, mean and std over its 3 seeds."""
    if name.startswith("seg_"):
        prefix = name.rsplit("_s", 1)[0]
        values = [float(r["test_miou"]) for r in test_rows
                  if r["model"].startswith(prefix + "_s")]
        return statistics.mean(values), statistics.stdev(values)
    return float(next(r["test_miou"] for r in test_rows if r["model"] == name)), 0.0


def main():
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5,
                         "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "legend.fontsize": 9.5})
    timing = read(RESULTS_DIR / "latency" / "e2e_summary.csv")
    test_rows = read(RESULTS_DIR / "test" / "summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    ax.axvspan(1, 100, color="tab:green", alpha=0.08, lw=0,
               label="Real-time feasible region (≤ 100 ms)")
    ax.axvline(100, color="0.3", linestyle="--", lw=1, label="10 Hz loop: 100 ms")
    for row in timing:
        name = row["pipeline"]
        median, p95 = float(row["median_ms"]), float(row["p95_ms"])
        miou, std = accuracy(test_rows, name)
        feasible = row["real_time_feasible"] == "True"
        ax.errorbar(median, miou, xerr=[[0], [p95 - median]], yerr=std or None,
                    fmt="o" if feasible else "s", ms=6, capsize=2, lw=1,
                    color="tab:green" if feasible else "tab:red")
        dx, dy, ha, va = OFFSETS[name]
        ax.annotate(LABELS[name], (median, miou), xytext=(dx, dy), ha=ha, va=va,
                    textcoords="offset points", fontsize=9)
    ax.plot(*PAPER, marker="*", ms=11, color="0.2", ls="none")
    ax.annotate("dark-fcn [Maturana 2018],\ndifferent split and GPU", PAPER,
                xytext=(-6, -8), textcoords="offset points", ha="right", va="top",
                fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1.5, 20000)
    ax.set_ylim(0.1, 0.55)
    ax.set_xlabel("End-to-end time per frame (ms)")
    ax.set_ylabel("Test mIoU")
    # Marker meaning, added as legend entries without plotting extra points.
    ax.plot([], [], "o", color="tab:green", label="Feasible: p95 ≤ 100 ms")
    ax.plot([], [], "s", color="tab:red", label="Not feasible: p95 > 100 ms")
    ax.legend(loc="lower right", title="Point = median; whisker = p95",
              title_fontsize=9.5)
    save_fig(fig, "latency_test_miou")


if __name__ == "__main__":
    main()
