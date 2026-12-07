"""Frozen SAM 2.1 image embeddings and area-weighted region features.

Usage: python -m src.sam_features --scheme grid32
Embedding extraction uses RGB only, so encoding test images is allowed. Region
labels are stored as metadata; this module never fits or scores a classifier.
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import CACHE_DIR, RESULTS_DIR, ROOT, set_seed


DEFAULTS = {
    "seed": 42,
    "scheme": "grid32",
    "split": "all",
    "limit": None,
    "model_config": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "checkpoint": r"C:\ml\me52042\models\sam2.1_hiera_small.pt",
    "device": "cuda",
}
NAMES = np.array([f"sam_{channel:03d}" for channel in range(256)])


def valid_embedding_rows(predictor, image_shape, embedding_height):
    """Map the original bottom edge through the predictor's actual transform.

    SAM2Transforms in the installed SAM 2.1 uses Resize((1024, 1024)),
    stretching the whole image: all 64 rows contain image content. The often
    quoted ceil(544 / 1024 * 64) = 34 applies to an aspect-preserving resize
    followed by bottom padding (SAM1), NOT this SAM2 transform. Reading the
    transformed edge avoids discarding the lower 30 rows of a stretched image.
    This assumes the transform anchors the image at the top left.
    """
    import torch

    height, width = image_shape[:2]
    transform = predictor._transforms
    edge = torch.tensor([[float(width), float(height)]])
    mapped = transform.transform_coords(edge, normalize=True,
                                        orig_hw=(height, width))
    fraction = float(mapped[0, 1]) / float(transform.resolution)
    return max(1, min(embedding_height,
                      math.ceil(fraction * embedding_height)))


def _valid_cached_embedding(path):
    """Reject incomplete, incorrectly shaped or non-finite cache entries."""
    if not path.exists():
        return False
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return (array.dtype == np.float16 and array.ndim == 3
                and array.shape[0] == 256 and 1 <= array.shape[1] <= 64
                and array.shape[2] == 64 and np.isfinite(array).all())
    except (OSError, ValueError, EOFError):
        return False


def _write_timing(records, requested, cached):
    """Keep per-image encoder seconds across resumptions; exclude cache hits."""
    path = RESULTS_DIR / "sam_features" / "timing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text()) if path.exists() else {}
    per_image = previous.get("embedding_seconds_by_iid", {})
    per_image.update(records)
    seconds = list(per_image.values())
    payload = {
        "model": "SAM 2.1 Hiera-S",
        "embedding_seconds_by_iid": per_image,
        "embedding_s_per_image": float(np.mean(seconds)) if seconds else None,
        "images_timed": len(seconds),
        "last_run_requested": requested,
        "last_run_cache_hits": cached,
        "last_run_encoded": len(records),
        "timing_scope": "set_image plus float16 CPU transfer; CUDA synchronised; "
                        "excludes model loading, RGB loading and disk writes; "
                        "includes first-image warm-up",
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def build_embeddings(iids, settings=None):
    """Resume RGB-only encoding, sharing the same cache across all schemes."""
    import torch
    from tqdm import tqdm

    from .data import load_rgb

    settings = {**DEFAULTS, **(settings or {})}
    directory = CACHE_DIR / "sam2_embed"
    directory.mkdir(parents=True, exist_ok=True)
    predictor = None  # Do not load the checkpoint if everything is cached.
    records = {}
    cached = 0
    try:
        for iid in tqdm(iids, desc="SAM 2.1 embeddings", disable=None):
            path = directory / f"{iid}.npy"
            if _valid_cached_embedding(path):
                cached += 1
                continue
            if predictor is None:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                model = build_sam2(settings["model_config"], settings["checkpoint"],
                                   device=settings["device"])
                model.eval()
                model.requires_grad_(False)
                predictor = SAM2ImagePredictor(model)

            image = load_rgb(iid)  # Full-resolution RGB; no labels or prompts.
            device = torch.device(settings["device"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            with torch.inference_mode():
                predictor.set_image(image)
                embedding = predictor._features["image_embed"]
                if tuple(embedding.shape) != (1, 256, 64, 64):
                    raise ValueError(f"Unexpected SAM2 embedding: {embedding.shape}")
                rows = valid_embedding_rows(predictor, image.shape, embedding.shape[-2])
                array = embedding[0, :, :rows, :].to(
                    device="cpu", dtype=torch.float16).numpy()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite SAM2 embedding for {iid}")
            # Atomic replacement prevents interrupted runs leaving valid-looking files.
            temporary = path.with_suffix(".npy.tmp")
            with temporary.open("wb") as handle:
                np.save(handle, array, allow_pickle=False)
            temporary.replace(path)
            records[iid] = elapsed
    finally:
        _write_timing(records, len(iids), cached)
    return directory


def pooled_features(embedding, region_map):
    """Return (R,256) float32 pixel-area means for contiguous region IDs.

    Transfer learning: frozen pretrained layers act as a feature extractor.
    Bilinear interpolation aligns encoder features with the half-resolution map.
    Every pixel contributes once, giving area weighting, including border cells.
    """
    import torch
    import torch.nn.functional as F

    embedding = np.asarray(embedding)
    region_map = np.asarray(region_map)
    if embedding.ndim != 3 or embedding.shape[0] != 256:
        raise ValueError("embedding must have shape (256, h, w)")
    if region_map.shape != (272, 512) or region_map.dtype.kind not in "iu":
        raise ValueError("region_map must be an integer array of shape (272,512)")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains non-finite values")
    ids = region_map.reshape(-1).astype(np.int64)
    if ids.min() < 0 or ids.max() >= ids.size:
        raise ValueError("region IDs must be non-negative and contiguous")
    areas = np.bincount(ids)
    if np.any(areas == 0):
        raise ValueError("region IDs must cover 0..R-1 without gaps")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        tensor = torch.tensor(embedding, dtype=torch.float32, device=device)[None]
        pixels = F.interpolate(tensor, size=region_map.shape, mode="bilinear",
                               align_corners=False)[0].flatten(1).T
        indices = torch.as_tensor(ids, device=device)
        sums = torch.zeros((len(areas), 256), dtype=torch.float32, device=device)
        # Vectorised bincount-style accumulation; no Python loop over regions.
        sums.index_add_(0, indices, pixels)
        counts = torch.as_tensor(areas, dtype=torch.float32, device=device)[:, None]
        return (sums / counts).cpu().numpy()


def build_feature_file(scheme, iids, split_info, embedding_dir):
    """Write exactly the shared feature-table keys, retaining every region."""
    from tqdm import tqdm

    from .data import load_cache
    from .regions import load_region_map, region_table

    cache_iids, _, labels = load_cache()
    label_index = {iid: index for index, iid in enumerate(cache_iids)}
    keys = ("X", "iid", "region_id", "label", "purity", "void_frac", "area",
            "split", "run_id")
    chunks = {key: [] for key in keys}
    for iid in tqdm(iids, desc=f"Pool {scheme} SAM features", disable=None):
        region_map = load_region_map(scheme, iid)
        embedding = np.load(embedding_dir / f"{iid}.npy", allow_pickle=False)
        features = pooled_features(embedding, region_map)
        table = region_table(region_map, labels[label_index[iid]])
        region_ids = np.asarray(table["region_id"], dtype=np.int32)
        if not np.array_equal(np.sort(region_ids), np.arange(len(features))):
            raise ValueError(f"region_table IDs do not match region map for {iid}")
        count = len(region_ids)
        split_name, run_id = split_info[iid]
        chunks["X"].append(features[region_ids])
        chunks["iid"].append(np.full(count, iid))
        chunks["region_id"].append(region_ids)
        chunks["label"].append(np.asarray(table["majority"], dtype=np.uint8))
        for key in ("purity", "void_frac", "area"):
            chunks[key].append(np.asarray(table[key], dtype=np.float32))
        chunks["split"].append(np.full(count, split_name))
        chunks["run_id"].append(np.full(count, run_id, dtype=np.int32))
    arrays = {key: np.concatenate(value) for key, value in chunks.items()}
    arrays["names"] = NAMES
    directory = CACHE_DIR / "features"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scheme}_sam2enc.npz"
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sam_features.yaml")
    parser.add_argument("--scheme", choices=("grid32", "sam1", "sam2"))
    parser.add_argument("--split", choices=("all", "train", "val", "test"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = DEFAULTS.copy()
    if args.config.exists():
        import yaml

        settings.update(yaml.safe_load(args.config.read_text()) or {})
    elif args.config != ROOT / "configs/sam_features.yaml":
        parser.error(f"Config does not exist: {args.config}")
    for key in ("scheme", "split", "limit"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if settings["scheme"] not in ("grid32", "sam1", "sam2"):
        parser.error("scheme must be grid32, sam1 or sam2")
    if settings["split"] not in ("all", "train", "val", "test"):
        parser.error("split must be all, train, val or test")
    if settings["limit"] is not None and settings["limit"] < 1:
        parser.error("limit must be positive")

    from .regions import load_split

    split_info = load_split()
    iids = sorted(iid for iid, (split_name, _) in split_info.items()
                  if settings["split"] == "all" or split_name == settings["split"])
    if settings["limit"] is not None:
        iids = iids[:settings["limit"]]
    if not iids:
        parser.error("No images selected")
    partial = settings["split"] != "all" or settings["limit"] is not None
    destination = CACHE_DIR / "features" / f"{settings['scheme']}_sam2enc.npz"
    # A pilot must never silently replace a complete table needed by other tasks.
    if partial and destination.exists():
        parser.error(f"Filtered run would overwrite {destination}; run without filters "
                     "to produce the complete table")
    if partial:
        print(f"Filtered run: feature table will contain only {len(iids)} images. "
              "Run without --split/--limit afterwards for the contract's ALL-image table.")
    set_seed(settings["seed"])
    embedding_dir = build_embeddings(iids, settings)
    path = build_feature_file(settings["scheme"], iids, split_info, embedding_dir)
    print(f"Saved {path} ({len(iids)} images)")


if __name__ == "__main__":
    main()
