"""Paper reward maps and safety-critical errors for selected cached predictions."""

import argparse

import numpy as np
from tqdm import tqdm

from . import plotting
from .classes import NON_TRAVERSABLE, REWARDS, TRAVERSABLE
from .config import CACHE_DIR, RESULTS_DIR, set_seed
from .data import load_cache
from .evaluate import confusion_matrix, metrics_from_confusion
from .uncertainty import (add_common_arguments, entropy_map, load_probabilities,
                          split_context, validate_arguments, write_json)


def reward_maps(probs):
    """Camera-frame stand-in for a mapping/planning cost grid.

    These are rewards: larger means more desirable, not a penalty cost.
    Smooth/rough trail = 1, grass = 0.1, all other classes = 0.
    """
    prediction = (probs.argmax(axis=-1) + 1).astype(np.uint8)
    return prediction, REWARDS[prediction], np.sum(probs * REWARDS[1:], axis=-1)


def unsafe_mask(target, prediction):
    """The shared safety metric's numerator as a per-pixel boolean mask."""
    return np.isin(target, NON_TRAVERSABLE) & np.isin(prediction, TRAVERSABLE)


def select_iids(selection, iids, metrics):
    if selection == "best3,worst3":
        # All-void images have undefined mIoU and cannot be ranked.
        ranked = sorted((iid for iid in iids if metrics[iid]["miou"] is not None),
                        key=lambda iid: (metrics[iid]["miou"], iid))
        if not ranked:
            raise ValueError("No labelled images available for best/worst ranking")
        best = sorted(ranked, key=lambda iid: (-metrics[iid]["miou"], iid))[:3]
        return list(dict.fromkeys(best + ranked[:3]))
    requested = list(dict.fromkeys(part.strip() for part in selection.split(",") if part.strip()))
    if not requested or any(iid not in iids for iid in requested):
        raise ValueError("--iids must name images in the requested split, or best3,worst3")
    return requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--iids", default="best3,worst3")
    args = parser.parse_args()
    validate_arguments(parser, args)
    set_seed(args.seed)
    iids, _ = split_context(args.split, args.final_test)
    cache_iids, images, labels = load_cache()
    lookup = {iid: index for index, iid in enumerate(cache_iids)}
    if args.iids != "best3,worst3":
        select_iids(args.iids, iids, {})  # Reject out-of-split selections early.
    map_dir = CACHE_DIR / "traversability" / args.run / args.split
    map_dir.mkdir(parents=True, exist_ok=True)
    per_image = {}
    total = np.zeros((9, 9), dtype=np.int64)
    # Score the whole split with src.evaluate, also for explicit selections.
    for iid in tqdm(iids, desc="Traversability scores", disable=None):
        probs = load_probabilities(args.run, args.split, iid)
        prediction = (probs.argmax(axis=-1) + 1).astype(np.uint8)
        cm = confusion_matrix(labels[lookup[iid]], prediction)
        total += cm
        per_image[iid] = metrics_from_confusion(cm)
        np.save(map_dir / f"{iid}_unsafe.npy", unsafe_mask(labels[lookup[iid]], prediction),
                allow_pickle=False)
    selected = select_iids(args.iids, iids, per_image)
    fig, axes = plotting.plt.subplots(len(selected), 5, squeeze=False,
                                     figsize=(plotting.width_inches(), 0.95 * len(selected) + 1.6),
                                     layout="constrained")
    titles = ("RGB", "Ground truth", "Prediction", "Expected reward", "Entropy")
    for row, iid in enumerate(selected):
        index = lookup[iid]
        target = labels[index]
        probs = load_probabilities(args.run, args.split, iid)
        prediction, reward, expected = reward_maps(probs)
        entropy = entropy_map(probs)
        # Large maps belong outside OneDrive. Void locations are excluded from
        # reward/uncertainty outputs; the unsafe mask is false at void pixels.
        keep = target != 0
        np.savez_compressed(map_dir / f"{iid}.npz", prediction=prediction,
                            reward=np.where(keep, reward, np.nan).astype(np.float32),
                            expected_reward=np.where(keep, expected, np.nan).astype(np.float32),
                            entropy=np.where(keep, entropy, np.nan).astype(np.float32))
        axes[row, 0].imshow(images[index])
        axes[row, 1].imshow(target, cmap=plotting.CLASS_CMAP, norm=plotting.CLASS_NORM)
        axes[row, 2].imshow(np.where(keep, prediction, 0), cmap=plotting.CLASS_CMAP,
                            norm=plotting.CLASS_NORM)
        reward_artist = axes[row, 3].imshow(np.ma.masked_where(~keep, expected),
                                           cmap="viridis", vmin=0, vmax=1)
        entropy_artist = axes[row, 4].imshow(np.ma.masked_where(~keep, entropy),
                                            cmap="magma", vmin=0, vmax=1)
        for column, ax in enumerate(axes[row]):
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[column])
        score = per_image[iid]["miou"]
        score_text = f"{score:.3f}" if score is not None else "undefined"
        axes[row, 0].set_ylabel(f"{iid}\nmIoU {score_text}")
    fig.colorbar(reward_artist, ax=axes[:, 3], location="bottom", shrink=0.8,
                 label="Expected reward (0–1)")
    fig.colorbar(entropy_artist, ax=axes[:, 4], location="bottom", shrink=0.8,
                 label="Normalised entropy (0–1)")
    plotting.mask_legend(fig, ncol=3).set_loc("outside lower center")
    stem = f"traversability_{args.run}_{args.split}"
    plotting.save_fig(fig, stem)
    write_json(RESULTS_DIR / "traversability" / f"{stem}.json",
               dict(run=args.run, split=args.split, seed=args.seed,
                    resolution="half (272,512)", selected_iids=selected,
                    rewards=REWARDS.tolist(), metrics=metrics_from_confusion(total),
                    per_image=per_image, maps_directory=str(map_dir),
                    map_note="Reward/entropy maps for selected images; NaN at void pixels. Boolean unsafe masks for every split image."))
    print(f"Saved {stem}; maps: {map_dir}")


if __name__ == "__main__":
    main()
