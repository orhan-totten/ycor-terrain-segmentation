"""Training-history figures from results/runs/<run>/history.csv (no training).

Usage:
    python -m src.fig_training --figure learning   # learning curves: TL seeds 42-44
    python -m src.fig_training --figure lr         # stage-1 learning-rate comparison

Validation mIoU here is the in-training half-resolution value used for
checkpoint selection, not the full-resolution metric reported elsewhere.
"""

import argparse
import csv

from .config import RESULTS_DIR
from .plotting import plt, save_fig

COLOURS = ("tab:blue", "tab:orange", "tab:green")


def history(run):
    with open(RESULTS_DIR / "runs" / run / "history.csv", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {key: [float(r[key]) for r in rows]
            for key in ("epoch", "stage", "loss", "val_loss", "val_miou")}


def style():
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 9})


def learning():
    fig, (loss_ax, miou_ax) = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True,
                                           layout="constrained")
    for seed, colour in zip((42, 43, 44), COLOURS):
        h = history(f"seg_mnv2_tl_s{seed}")
        loss_ax.plot(h["epoch"], h["loss"], color=colour, label=f"Seed {seed}")
        loss_ax.plot(h["epoch"], h["val_loss"], color=colour, linestyle="--")
        miou_ax.plot(h["epoch"], h["val_miou"], color=colour, marker=".")
        best = max(range(len(h["epoch"])), key=lambda i: h["val_miou"][i])
        miou_ax.plot(h["epoch"][best], h["val_miou"][best], "*", ms=12, color=colour)
    for ax in (loss_ax, miou_ax):
        ax.axvline(10.5, color="0.4", linestyle=":", lw=1.2)
    loss_ax.text(10.7, 0.97, "Stage 2: encoder unfrozen →", transform=loss_ax.get_xaxis_transform(),
                 va="top", fontsize=9.5)
    loss_ax.text(10.3, 0.97, "← Stage 1: frozen", transform=loss_ax.get_xaxis_transform(),
                 va="top", ha="right", fontsize=9.5)
    loss_ax.set(ylabel="Weighted cross-entropy loss")
    # One shared legend: colour = seed; line style = train (solid) / validation (dashed).
    loss_ax.plot([], [], color="0.2", label="Train loss")
    loss_ax.plot([], [], color="0.2", linestyle="--", label="Validation loss")
    fig.legend(loc="outside upper center", ncol=5, fontsize=9)
    miou_ax.set(xlabel="Epoch", ylabel="Validation mIoU\n(half-res, ★ = best checkpoint)")
    save_fig(fig, "learning_curves_tl")


def lr():
    fig, (loss_ax, miou_ax) = plt.subplots(1, 2, figsize=(6.5, 3.2), layout="constrained")
    for tag, colour in zip(("1e-4", "1e-3", "1e-2"), COLOURS):
        h = history(f"seg_mnv2_tl_lr{tag}_s42")
        loss_ax.plot(h["epoch"], h["loss"], color=colour, label=f"lr {tag}, train")
        loss_ax.plot(h["epoch"], h["val_loss"], color=colour, linestyle="--",
                     label=f"lr {tag}, validation")
        miou_ax.plot(h["epoch"], h["val_miou"], color=colour, marker=".", label=f"lr {tag}")
    loss_ax.set(xlabel="Epoch", ylabel="Weighted cross-entropy loss")
    loss_ax.legend(fontsize=8)
    miou_ax.set(xlabel="Epoch", ylabel="Validation mIoU (half-res)")
    miou_ax.legend()
    save_fig(fig, "lr_comparison_tl_stage1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", required=True, choices=("learning", "lr"))
    style()
    {"learning": learning, "lr": lr}[parser.parse_args().figure]()


if __name__ == "__main__":
    main()
