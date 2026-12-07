"""Curse-of-dimensionality curves, hand-crafted vs SAM 2.1 encoder.

Usage: ``python -m src.fig_curse`` after
``python -m src.dimred --scheme grid32 --featset hand`` and
``python -m src.dimred --scheme grid32 --featset sam2enc --pca-only``.
Same regions (grid32), same PCA + balanced logistic regression, TRAIN fit,
VAL scored (region level). Dotted lines: components for 95% TRAIN variance.
"""

import json

from .config import RESULTS_DIR
from .plotting import plt, save_fig

SERIES = (("grid32_hand", "Hand-crafted (93 features)", "o", "tab:blue"),
          ("grid32_sam2enc", "SAM 2.1 encoder (256 features)", "s", "tab:orange"))


def main():
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    for tag, label, marker, colour in SERIES:
        pca = json.loads((RESULTS_DIR / "dimred" / f"{tag}.json").read_text())["pca"]
        ks = [row["components"] for row in pca["curse_curve"]]
        f1 = [row["val_region_metrics"]["macro_f1"] for row in pca["curse_curve"]]
        ax.plot(ks, f1, marker=marker, color=colour, label=label)
        n95 = pca["components_95_percent"]
        ax.axvline(n95, color=colour, linestyle=":", lw=1.2,
                   label=f"95% TRAIN variance: {n95} components")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 256], ["2", "4", "8", "16", "32", "64", "128", "256"])
    ax.set(xlabel="Number of PCA components (log scale)", ylabel="VAL region macro-F1",
           ylim=(0, 1))
    ax.legend(loc="lower right")
    save_fig(fig, "curse_hand_vs_sam2enc")


if __name__ == "__main__":
    main()
