"""Row-normalised TEST confusion matrices for the two headline pipelines.

Usage: ``python -m src.fig_test_confusion`` after the test run.
Reads results/test/*_test.json only (no scoring). Headline pair:
grid32 + SAM 2.1 features (SVM) against the median-seed transfer-learning U-Net.
Drawn at full text width (printed size): 11 pt text, cell values 9 pt.
"""

import json

import numpy as np

from .classes import SHORT_NAMES
from .config import RESULTS_DIR
from .plotting import FULL_WIDTH, plt, report_style, save_fig

PANELS = (("grid32_sam2enc", "grid32 + SAM 2.1\nfeatures (SVM)"),
          ("seg_mnv2_tl_s42", "U-Net (transfer\nlearning), seed 42"))


def main():
    report_style()
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 4.4), sharey=True, layout="constrained")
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
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor")
    axes[0].set_ylabel("True class")
    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02,
                 label="Fraction of true-class pixels")
    save_fig(fig, "test_confusion_headline")


if __name__ == "__main__":
    main()
