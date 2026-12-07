"""Test mIoU against end-to-end time per frame (measured pipelines only).

Usage: python -m src.fig_latency   (after src.latency_e2e)

Points at the median time; whiskers to the 95th percentile. U-Net accuracy is
the mean of three seeds (bar = standard deviation), latency that of seed 42.
"""

import csv
import statistics

from .config import RESULTS_DIR
from .plotting import FULL_WIDTH, plt, report_style, save_fig

LABELS = {
    "mode_baseline": "Mode baseline",
    "grid32_hand": "grid32 + hand",
    "grid32_sam2enc": "grid32 + SAM 2.1 features",
    "sam1_hand": "SAM 1 + hand",
    "sam1_sam2enc": "SAM 1 + SAM 2.1 features",
    "seg_mnv2_tl_s42": "U-Net (transfer learning)",
    "seg_mnv2_scratch_s42": "U-Net (scratch)",
}
# Label placement (offset in points, horizontal and vertical alignment), set by hand
# so that no two labels overlap at print size.
OFFSETS = {
    "mode_baseline": (6, 4, "left", "bottom"),
    "grid32_hand": (8, -6, "left", "top"),
    "grid32_sam2enc": (0, 7, "left", "bottom"),
    "sam1_hand": (-9, -2, "right", "top"),
    "sam1_sam2enc": (-9, 1, "right", "center"),
    "seg_mnv2_tl_s42": (-10, -1, "right", "top"),
    "seg_mnv2_scratch_s42": (-10, -17, "right", "top"),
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
    report_style()
    timing = read(RESULTS_DIR / "latency" / "e2e_summary.csv")
    test_rows = read(RESULTS_DIR / "test" / "summary.csv")
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 5.0), layout="constrained")
    ax.axvspan(1, 100, color="tab:green", alpha=0.08, lw=0,
               label="Real-time region (p95 ≤ 100 ms)")
    ax.axvline(100, color="0.3", linestyle="--", lw=1, label="10 Hz loop (100 ms)")
    for row in timing:
        name = row["pipeline"]
        median, p95 = float(row["median_ms"]), float(row["p95_ms"])
        miou, std = accuracy(test_rows, name)
        feasible = row["real_time_feasible"] == "True"
        ax.errorbar(median, miou, xerr=[[0], [p95 - median]], yerr=std or None,
                    fmt="o" if feasible else "s", ms=6, capsize=3, lw=1.2,
                    color="tab:green" if feasible else "tab:red")
        dx, dy, ha, va = OFFSETS[name]
        ax.annotate(LABELS[name], (median, miou), xytext=(dx, dy), ha=ha, va=va,
                    textcoords="offset points", fontsize=11)
    ax.set_xscale("log")
    ax.set_xlim(1.5, 20000)
    ax.set_ylim(0.1, 0.55)
    ax.set_xlabel("End-to-end time per frame (ms)")
    ax.set_ylabel("Test mIoU")
    # Marker and bar meanings, added as legend entries without plotting extra points.
    ax.plot([], [], "o", color="tab:green", label="Meets p95 ≤ 100 ms")
    ax.plot([], [], "s", color="tab:red", label="Misses p95 ≤ 100 ms")
    ax.plot([], [], marker="|", ms=12, mew=1.2, color="0.3", ls="none",
            label="Bar: std over 3 seeds")
    ax.plot([], [], marker="_", ms=12, mew=1.2, color="0.3", ls="none",
            label="Whisker: median to p95 time")
    fig.legend(loc="outside lower center", ncol=2, handlelength=1.2, columnspacing=1.0)
    save_fig(fig, "latency_test_miou")


if __name__ == "__main__":
    main()
