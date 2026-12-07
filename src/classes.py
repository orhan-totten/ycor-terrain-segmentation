"""YCOR palette and class definitions; all other modules import these."""

import numpy as np
from PIL import Image

# (index, descriptive name, short name, RGB colour)
CLASSES = (
    (0, "void / unlabelled", "Void", (255, 255, 255)),
    (1, "smooth trail", "Smooth", (178, 176, 153)),
    (2, "traversable grass", "Grass", (128, 255, 0)),
    (3, "rough trail", "Rough", (156, 76, 30)),
    (4, "puddle", "Puddle", (255, 0, 128)),
    (5, "obstacle", "Obstacle", (255, 0, 0)),
    (6, "non-traversable low vegetation", "Low veg", (0, 160, 0)),
    (7, "high vegetation", "High veg", (40, 80, 0)),
    (8, "sky", "Sky", (1, 88, 255)),
)
VOID = 0
TRAIN_CLASSES = tuple(range(1, 9))
NAMES = tuple(row[1] for row in CLASSES)
SHORT_NAMES = tuple(row[2] for row in CLASSES)
RGB = np.array([row[3] for row in CLASSES], dtype=np.uint8)
REWARDS = np.array([0, 1, 0.1, 1, 0, 0, 0, 0, 0], dtype=float)
TRAVERSABLE = (1, 2, 3)
NON_TRAVERSABLE = (4, 5, 6, 7)


def verify_palette(path):
    """Assert that an actual indexed PNG uses the expected nine colours."""
    with Image.open(path) as image:
        assert image.mode == "P", f"Expected palette mode: {path}"
        palette = np.array(image.getpalette()[:27], dtype=np.uint8).reshape(9, 3)
        np.testing.assert_array_equal(palette, RGB)
        assert np.asarray(image).max() <= 8
    return palette
