"""Curse-of-dimensionality curves, hand-crafted vs SAM 2.1 features.

Usage: ``python -m src.fig_curse`` after
``python -m src.dimred --scheme grid32 --featset hand`` and
``python -m src.dimred --scheme grid32 --featset sam2enc --pca-only``.
Same regions (grid32), same PCA + balanced logistic regression, TRAIN fit,
VAL scored (region level). Dotted lines: components for 95% TRAIN variance.
Drawn at half text width (printed size), 11 pt text.
"""

import json

from .config import RESULTS_DIR
from .plotting import HALF_WIDTH, plt, report_style, save_fig

SERIES = (("grid32_hand", "Hand-crafted (93)", "o", "tab:blue"),
          ("grid32_sam2enc", "SAM 2.1 features (256)", "s", "tab:orange"))


def main():
    report_style()
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 4.6), layout="constrained")
    for tag, label, marker, colour in SERIES:
        pca = json.loads((RESULTS_DIR / "dimred" / f"{tag}.json").read_text())["pca"]
        ks = [row["components"] for row in pca["curse_curve"]]
        f1 = [row["val_region_metrics"]["macro_f1"] for row in pca["curse_curve"]]
        ax.plot(ks, f1, marker=marker, ms=5, color=colour, label=label)
        n95 = pca["components_95_percent"]
        ax.axvline(n95, color=colour, linestyle=":", lw=1.4,
                   label=f"95% variance: {n95}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32, 128], ["2", "8", "32", "128"])
    ax.set_xticks([4, 16, 64, 256], minor=True)
    ax.set_xticklabels([], minor=True)
    ax.set(xlabel="PCA components (log scale)", ylabel="VAL region macro-F1",
           ylim=(0.25, 0.55))
    fig.legend(loc="outside upper center", ncol=1, handlelength=1.6)
    save_fig(fig, "curse_hand_vs_sam2enc")


if __name__ == "__main__":
    main()
