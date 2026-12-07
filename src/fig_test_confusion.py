"""Row-normalised TEST confusion matrices for the two headline pipelines.

Usage: ``python -m src.fig_test_confusion`` after the test run.
Reads results/test/*_test.json only (no scoring). 6.5 in wide,
10.5 pt text, cell text >= 9 pt, vector PDF plus 300 dpi PNG.
"""

import json

import numpy as np

from .classes import SHORT_NAMES
from .config import RESULTS_DIR
from .plotting import plt, save_fig

PANELS = (("sam1_sam2enc", "SAM 1 + SAM2enc (SVC)"),
          ("seg_mnv2_tl_s42", "MobileNetV2 TL (median seed)"))


def main():
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 10.5,
                         "axes.labelsize": 10.5, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 4.3), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, PANELS):
        metrics = json.loads((RESULTS_DIR / "test" / f"{name}_test.json").read_text())
        # Drop the void row/column: void GT is ignored and void is never predicted.
        cm = np.asarray(metrics["row_normalised_confusion"])[1:, 1:]
        image = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{cm[i, j]:.2f}"[1:] if cm[i, j] < 1 else "1", fontsize=9,
                        ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set(xticks=range(8), yticks=range(8), xticklabels=SHORT_NAMES[1:],
               yticklabels=SHORT_NAMES[1:], xlabel="Predicted class",
               title=f"{title}\ntest mIoU {metrics['miou']:.3f}")
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    axes[0].set_ylabel("True class")
    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02,
                 label="Fraction of true-class pixels")
    save_fig(fig, "test_confusion_headline")


if __name__ == "__main__":
    main()
