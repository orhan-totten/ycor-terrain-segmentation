"""Produce five diverse RGB/overlay pairs for human label-name confirmation."""

import numpy as np

from .classes import RGB
from .data import load_cache
from .plotting import mask_legend, plt, save_fig, width_inches


def diverse_indices(images, labels, count=5):
    """Greedy diversity in colour and class composition, starting with puddles."""
    histograms = np.array([np.bincount(mask.ravel(), minlength=9) / mask.size
                           for mask in labels])
    colours = np.array([image[::8, ::8].mean(axis=(0, 1)) / 255 for image in images])
    features = np.column_stack((histograms, colours))
    selected = [int(histograms[:, 4].argmax())]
    while len(selected) < count:
        distances = ((features[:, None] - features[selected]) ** 2).sum(axis=2).min(axis=1)
        distances[selected] = -1
        selected.append(int(distances.argmax()))
    return selected


def sample_figure(iids, images, labels, indices, name):
    fig, axes = plt.subplots(len(indices), 2, figsize=(width_inches(), 10.5))
    for row, index in enumerate(indices):
        rgb, mask = images[index], labels[index]
        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow((0.55 * rgb + 0.45 * RGB[mask]).astype(np.uint8))
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].set_title(iids[index])
    axes[0, 1].set_title("Mask overlay (45%)")
    mask_legend(fig)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.18, hspace=0.25)
    save_fig(fig, name)


def main():
    iids, images, labels = load_cache()
    selected = diverse_indices(images, labels)
    sample_figure(iids, images, labels, selected, "review/label_check")
    print("Label palette checked; confirm class names visually in:",
          [iids[i] for i in selected])


if __name__ == "__main__":
    main()
