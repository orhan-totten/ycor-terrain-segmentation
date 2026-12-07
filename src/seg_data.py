"""Half-resolution segmentation batches, TRAIN augmentation and loss weights."""

import os

os.environ["KERAS_BACKEND"] = "torch"  # Must precede importing Keras.

import json
import math

import cv2
import keras
import numpy as np

from .config import SEED, SPLITS_DIR
from .data import load_cache


def median_frequency_weights(train_labels):
    """Eigen & Fergus: frequency uses only images containing that class.

    Absent classes get weight zero rather than an infinite loss weight.
    Iterate over images so memory-mapped TRAIN labels need not be copied.
    """
    pixels = np.zeros(9, dtype=np.float64)
    denominators = np.zeros(9, dtype=np.float64)
    for label in train_labels:
        label = np.asarray(label)
        if label.ndim != 2 or np.any((label < 0) | (label > 8)):
            raise ValueError("Expected 2-D class-index masks with labels 0..8")
        counts = np.bincount(label.astype(np.int32).ravel(), minlength=9)
        pixels += counts
        denominators[counts > 0] += label.size
    frequency = np.divide(pixels, denominators, out=np.zeros(9),
                          where=denominators > 0)
    present = frequency[1:] > 0  # Void is excluded from the median.
    weights = np.zeros(9, dtype=np.float32)
    if present.any():
        median = np.median(frequency[1:][present])
        classes = np.flatnonzero(present) + 1
        weights[classes] = median / frequency[classes]
    print("TRAIN median-frequency weights (classes 0..8):", weights.tolist())
    return weights


def _augment(image, label, rng):
    """Apply the same geometric transform to RGB and its integer mask."""
    height, width = label.shape
    if rng.random() < 0.5:
        image, label = image[:, ::-1], label[:, ::-1]
    # No vertical flip: sky is always at the top.
    scale = rng.uniform(0.8, 1.2)
    scaled_h, scaled_w = round(height * scale), round(width * scale)
    image = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    label = cv2.resize(label, (scaled_w, scaled_h), interpolation=cv2.INTER_NEAREST)
    # Randomly crop enlarged images, or randomly position smaller ones in void.
    crop_y = int(rng.integers(max(scaled_h - height, 0) + 1))
    crop_x = int(rng.integers(max(scaled_w - width, 0) + 1))
    image = image[crop_y:crop_y + height, crop_x:crop_x + width]
    label = label[crop_y:crop_y + height, crop_x:crop_x + width]
    pad_y = int(rng.integers(height - image.shape[0] + 1))
    pad_x = int(rng.integers(width - image.shape[1] + 1))
    bottom, right = height - image.shape[0] - pad_y, width - image.shape[1] - pad_x
    image = cv2.copyMakeBorder(image, pad_y, bottom, pad_x, right,
                               cv2.BORDER_CONSTANT, value=0)
    label = cv2.copyMakeBorder(label, pad_y, bottom, pad_x, right,
                               cv2.BORDER_CONSTANT, value=0)
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2),
                                    rng.uniform(-5, 5), 1.0)
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    label = cv2.warpAffine(label, matrix, (width, height), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Camera error sources: brightness/contrast/saturation mimic lighting variation.
    image = image.astype(np.float32) * rng.uniform(0.8, 1.2)
    mean = image.mean(axis=(0, 1), keepdims=True)
    image = (image - mean) * rng.uniform(0.8, 1.2) + mean
    image = np.clip(image, 0, 255).astype(np.float32)
    hsv = cv2.cvtColor(image / 255.0, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 1)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255.0
    return np.clip(image, 0, 255), label


class SegDataset(keras.utils.PyDataset):
    """Yield (RGB, sparse targets, pixel weights) with 16 bottom void rows.

    ``class_weights`` stores the printed TRAIN-only weights for run metadata.
    Validation never augments or shuffles. TEST access requires final_test=True;
    the caller must forward its explicit --final-test flag.
    """

    def __init__(self, split, batch_size, augment, seed=SEED, *, workers=1,
                 use_multiprocessing=False, max_queue_size=10, final_test=False):
        super().__init__(workers=workers, use_multiprocessing=use_multiprocessing,
                         max_queue_size=max_queue_size)
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if split == "test" and not final_test:
            raise ValueError("TEST requires an explicit --final-test flag")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.split, self.batch_size = split, batch_size
        self.augment = bool(augment and split == "train")
        self.seed, self.epoch = int(seed), 0
        iids, self.images, self.labels = load_cache()
        split_data = json.loads((SPLITS_DIR / "split_v1.json").read_text())
        lookup = {str(iid): index for index, iid in enumerate(iids)}
        self.iids = list(split_data["splits"][split]["iids"])
        self.indices = np.array([lookup[iid] for iid in self.iids], dtype=np.int64)
        train_indices = [lookup[iid] for iid in split_data["splits"]["train"]["iids"]]
        self.class_weights = median_frequency_weights(self.labels[i] for i in train_indices)
        self.set_epoch(0)

    def set_epoch(self, epoch):
        # Rebuild the same mini-batch order without relying on earlier epochs.
        self.epoch = int(epoch)
        self.order = np.arange(len(self.indices))
        if self.split == "train":
            self.order = np.random.default_rng([self.seed, self.epoch]).permutation(
                len(self.indices))

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        selected = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        x = np.zeros((len(selected), 288, 512, 3), dtype=np.float32)
        y = np.zeros((len(selected), 288, 512), dtype=np.int32)
        # Each batch has its own augmentation stream, including after a resume.
        rng = np.random.default_rng([self.seed, self.epoch, int(index)])
        for row, position in enumerate(selected):
            cache_index = self.indices[position]
            image = np.asarray(self.images[cache_index], dtype=np.float32)
            label = np.asarray(self.labels[cache_index], dtype=np.uint8)
            if image.shape != (272, 512, 3) or label.shape != (272, 512):
                raise ValueError("Expected half-resolution cache at 272x512")
            if self.augment:
                image, label = _augment(image, label, rng)
            x[row, :272] = image
            y[row, :272] = label
        w = self.class_weights[y]  # Void, including all padding, has zero weight.
        return x, y, w

    def on_epoch_end(self):
        # train_seg sets the epoch explicitly; Keras may call this extra times.
        pass
