"""Pipeline diagram (the two branches, the split and the evaluation).

Usage: ``python -m src.fig_pipeline``. Drawing only; every
number in a box is taken from results_log.md / split_v1.
"""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .plotting import plt, save_fig

GREY, BLUE, ORANGE, GREEN = "#e8e8e8", "#dbe9f6", "#fde3cf", "#e2f0d9"
BOXES = {
    # key: (x, y, width, height, text, face colour)
    "data": (0.01, 0.84, 0.33, 0.14,
             "Yamaha-CMU Off-Road dataset\n1,076 RGB images in 44 runs\n8 classes + void", GREY),
    "split": (0.41, 0.84, 0.58, 0.14,
              "split_v1: whole runs, constrained random search (seed 42)\n"
              "TRAIN 753  /  VAL 162  /  TEST 161 images", GREY),
    "regions": (0.01, 0.47, 0.225, 0.21,
                "Regions\n32×32 grid\nor\nSAM 1 masks", BLUE),
    "features": (0.255, 0.47, 0.225, 0.21,
                 "Region features\nhand-crafted (93)\nor\nfrozen SAM 2.1 (256)", BLUE),
    "classifiers": (0.01, 0.23, 0.47, 0.17,
                    "LR / LDA / RF / SVC / MLP + imbalance method,\n"
                    "chosen by run-grouped 5-fold CV on TRAIN;\n"
                    "region class painted back to pixels", BLUE),
    "cnn": (0.52, 0.47, 0.47, 0.21,
            "MobileNetV2 U-Net, half-res input\n"
            "transfer learning (frozen, then fine-tuned)\n"
            "or from scratch; 3 seeds each", ORANGE),
    "cnn_select": (0.52, 0.23, 0.47, 0.17,
                   "AdamW, cosine schedule, early stopping;\n"
                   "checkpoint = best VAL mIoU;\n"
                   "probabilities upsampled to full resolution", ORANGE),
    "eval": (0.01, 0.01, 0.98, 0.15,
             "TEST scored once at full resolution (void ignored), protocol fixed beforehand:\n"
             "mIoU, macro-F1, unsafe fraction, image- and run-level bootstrap CIs,\n"
             "paired differences, end-to-end latency, cost maps", GREEN),
}
HEADINGS = ((0.245, 0.735, "Classical branch: 2×2 design"),
            (0.755, 0.735, "End-to-end CNN branch"))


def main():
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.set_axis_off()
    for x, y, w, h, text, colour in BOXES.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    facecolor=colour, edgecolor="0.3", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9,
                linespacing=1.3)
    for x, y, text in HEADINGS:
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5, weight="bold")
    arrows = (((0.34, 0.91), (0.41, 0.91)),     # data -> split
              ((0.55, 0.84), (0.245, 0.755)),   # split -> classical heading
              ((0.85, 0.84), (0.755, 0.755)),   # split -> CNN heading
              ((0.235, 0.575), (0.255, 0.575)), # regions -> features
              ((0.245, 0.47), (0.245, 0.40)),   # features -> classifiers
              ((0.755, 0.47), (0.755, 0.40)),   # cnn -> selection
              ((0.245, 0.23), (0.40, 0.16)),    # classifiers -> eval
              ((0.755, 0.23), (0.60, 0.16)))    # selection -> eval
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, lw=1,
                                     color="0.25", shrinkA=1, shrinkB=1))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    save_fig(fig, "pipeline")


if __name__ == "__main__":
    main()
