"""Indexed-label loading and half-resolution uint8 caches (no augmentation)."""

import json
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .classes import verify_palette
from .config import CACHE_DIR, DATA_DIR, HALF_SIZE, ROOT


def list_iids():
    """Return numerically ordered sample directory names."""
    iids = sorted(p.name for p in DATA_DIR.glob("iid[0-9]*") if p.is_dir())
    if not iids:
        raise FileNotFoundError(f"No iid directories in {DATA_DIR}")
    for iid in iids:
        for name in ("rgb.jpg", "labels.png"):
            if not (DATA_DIR / iid / name).is_file():
                raise FileNotFoundError(DATA_DIR / iid / name)
    return iids


def load_rgb(iid):
    with Image.open(DATA_DIR / iid / "rgb.jpg") as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)


def load_full_label(iid):
    """Preserve palette indices; never convert a label image to RGB."""
    path = DATA_DIR / iid / "labels.png"
    verify_palette(path)
    with Image.open(path) as image:
        label = np.array(image, dtype=np.uint8)
    if label.shape != (544, 1024):
        raise ValueError(f"Unexpected label shape for {iid}: {label.shape}")
    return label


def load_cache():
    """Build once, then memory-map ordered RGB and mask arrays read-only."""
    iids = list_iids()
    # Resolve the path before creating anything: no cache inside OneDrive.
    if "onedrive" in str(CACHE_DIR).lower() or CACHE_DIR.is_relative_to(ROOT.parent):
        raise ValueError("ME52042_CACHE must be outside OneDrive and the project")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = CACHE_DIR / "half_v1.json"
    image_path = CACHE_DIR / "rgb_half_v1.npy"
    label_path = CACHE_DIR / "labels_half_v1.npy"
    metadata = {"iids": iids, "size": list(HALF_SIZE), "data_dir": str(DATA_DIR)}
    valid = (metadata_path.exists() and image_path.exists() and label_path.exists()
             and json.loads(metadata_path.read_text()) == metadata)
    if not valid:
        height, width = HALF_SIZE[1], HALF_SIZE[0]
        images = np.lib.format.open_memmap(image_path, mode="w+", dtype="uint8",
                                          shape=(len(iids), height, width, 3))
        labels = np.lib.format.open_memmap(label_path, mode="w+", dtype="uint8",
                                          shape=(len(iids), height, width))
        for index, iid in enumerate(tqdm(iids, desc="Half-resolution cache", disable=None)):
            rgb = load_rgb(iid)
            if rgb.shape != (544, 1024, 3):
                raise ValueError(f"Unexpected RGB shape for {iid}: {rgb.shape}")
            images[index] = cv2.resize(rgb, HALF_SIZE, interpolation=cv2.INTER_AREA)
            labels[index] = cv2.resize(load_full_label(iid), HALF_SIZE,
                                      interpolation=cv2.INTER_NEAREST)
        images.flush()
        labels.flush()
        del images, labels
        metadata_path.write_text(json.dumps(metadata, indent=2))
    return iids, np.load(image_path, mmap_mode="r"), np.load(label_path, mmap_mode="r")


def pixel_mode(labels, indices):
    """Mode over classes 1..8 only; ties (also all-void locations) choose class 1."""
    counts = np.zeros((9, *labels.shape[1:]), dtype=np.uint16)
    for index in indices:
        for cls in range(9):
            counts[cls] += labels[index] == cls
    return (1 + counts[1:9].argmax(axis=0)).astype(np.uint8)


if __name__ == "__main__":
    names, images, labels = load_cache()
    print(f"Cached {len(names)} images: {images.shape}, {labels.shape}; {CACHE_DIR}")
