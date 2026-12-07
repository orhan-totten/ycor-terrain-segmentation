"""Regular-grid regions and shared, void-aware region statistics."""

import argparse
import json

import numpy as np
import yaml
from tqdm import tqdm

from .config import CACHE_DIR, RESULTS_DIR, ROOT, SEED, SPLITS_DIR, set_seed
from .data import load_cache


def load_split():
    """Map each image to its frozen split and contiguous-session run id."""
    split = json.loads((SPLITS_DIR / "split_v1.json").read_text())
    runs = {}
    for run in split["runs"]:
        for iid in run["iids"]:
            if iid in runs:
                raise ValueError(f"Duplicate run membership: {iid}")
            runs[iid] = int(run["id"])
    result = {}
    for name in ("train", "val", "test"):
        for iid in split["splits"][name]["iids"]:
            if iid in result:
                raise ValueError(f"Duplicate split membership: {iid}")
            result[iid] = (name, runs[iid])
    if result.keys() != runs.keys():
        raise ValueError("Split and run image memberships differ")
    return result


def grid_region_map(height=272, width=512, cell=32):
    """Row-major windows; retain partial cells at the image boundary."""
    if any(not isinstance(v, (int, np.integer)) or v <= 0
           for v in (height, width, cell)):
        raise ValueError("height, width and cell must be positive integers")
    columns = (width + cell - 1) // cell
    return ((np.arange(height)[:, None] // cell) * columns
            + np.arange(width)[None, :] // cell).astype(np.int32)


def _validate_region_map(region_map):
    region_map = np.asarray(region_map)
    if (region_map.ndim != 2 or not region_map.size
            or not np.issubdtype(region_map.dtype, np.integer)
            or np.any(region_map < 0)):
        raise ValueError("Expected a nonempty 2-D nonnegative integer region map")
    ids = region_map.ravel().astype(np.int64)
    # IDs must be dense, so arrays can be indexed directly by region id.
    if ids.max() >= ids.size:
        raise ValueError("Region ids must be contiguous from zero")
    area = np.bincount(ids)
    if np.any(area == 0):
        raise ValueError("Region ids must be contiguous from zero")
    return region_map, ids, area


def region_table(region_map, label):
    """Compute window labels and spatial priors; void is missing data.

    Majority ties choose the lowest class id. All-void regions have majority
    and purity zero. Centroids use pixel indices divided by H-1 and W-1.
    """
    region_map, ids, area = _validate_region_map(region_map)
    label = np.asarray(label)
    if (label.shape != region_map.shape
            or not np.issubdtype(label.dtype, np.integer)
            or np.any((label < 0) | (label > 8))):
        raise ValueError("Labels must match the region map and contain integers 0..8")
    n_regions = len(area)
    counts = np.bincount(9 * ids + label.ravel().astype(np.int64),
                         minlength=9 * n_regions).reshape(n_regions, 9)
    labelled = counts[:, 1:].sum(axis=1)
    majority = (counts[:, 1:].argmax(axis=1) + 1).astype(np.uint8)
    majority[labelled == 0] = 0
    purity = np.divide(counts[:, 1:].max(axis=1), labelled,
                       out=np.zeros(n_regions, dtype=float), where=labelled > 0)
    height, width = region_map.shape
    yy, xx = np.indices(region_map.shape)
    return {
        "region_id": np.arange(n_regions, dtype=np.int32),
        "area": area,
        "void_frac": (counts[:, 0] / area).astype(np.float32),
        "majority": majority,
        "purity": purity.astype(np.float32),
        "cy": (np.bincount(ids, weights=yy.ravel()) / area
               / max(height - 1, 1)).astype(np.float32),
        "cx": (np.bincount(ids, weights=xx.ravel()) / area
               / max(width - 1, 1)).astype(np.float32),
    }


def load_region_map(scheme, iid):
    """Load any scheme through the same per-image cache format."""
    for part in (scheme, iid):
        if not part or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in part):
            raise ValueError("Scheme and iid must be simple cache names")
    with np.load(CACHE_DIR / "regions" / scheme / f"{iid}.npz",
                 allow_pickle=False) as cached:
        region_map = cached["region_map"]
    _validate_region_map(region_map)
    if region_map.shape != (272, 512) or region_map.dtype != np.int32:
        raise ValueError("Cached region maps must be int32 with shape (272, 512)")
    return region_map


def build_grid_cache():
    """Cache grid32 for all images and describe the training-sample filter.

    This is a descriptive label audit, not test-set prediction scoring.
    Per-class drop rates group regions by their void-aware majority label;
    class 0 records all-void regions, which always fail the filter.
    """
    iids, _, labels = load_cache()
    directory = CACHE_DIR / "regions" / "grid32"
    directory.mkdir(parents=True, exist_ok=True)
    region_map = grid_region_map()
    totals = np.zeros(9, dtype=np.int64)
    dropped = np.zeros(9, dtype=np.int64)
    purities = []
    counts = {}
    for index, iid in enumerate(tqdm(iids, desc="Grid regions", disable=None)):
        np.savez_compressed(directory / f"{iid}.npz", region_map=region_map)
        table = region_table(region_map, labels[index])
        drop = (table["void_frac"] > 0.5) | (table["purity"] < 0.6)
        totals += np.bincount(table["majority"], minlength=9)
        dropped += np.bincount(table["majority"][drop], minlength=9)
        purities.append(table["purity"])
        counts[iid] = len(table["region_id"])
    percentiles = [0, 5, 25, 50, 75, 95, 100]
    summary = {
        "scheme": "grid32", "n_images": len(iids), "shape": [272, 512],
        "cell": 32, "regions_per_image": counts,
        "training_sample_rule": "drop void_frac > 0.5 or purity < 0.6",
        "n_regions": int(totals.sum()), "n_dropped": int(dropped.sum()),
        "dropped_percent": float(100 * dropped.sum() / totals.sum()),
        "per_class_basis": "void-aware majority; 0 means all void",
        "per_class": {str(cls): {
            "n_regions": int(totals[cls]), "n_dropped": int(dropped[cls]),
            "dropped_percent": float(100 * dropped[cls] / totals[cls]) if totals[cls] else None,
        } for cls in range(9)},
        "purity_percentiles": dict(zip(map(str, percentiles),
                                       np.percentile(np.concatenate(purities), percentiles).tolist())),
    }
    output = RESULTS_DIR / "regions" / "grid32_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regions_grid32.yaml")
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text())
    if (config["scheme"], config["height"], config["width"], config["cell"]) != ("grid32", 272, 512, 32):
        raise ValueError("This builder requires grid32 at 272x512 with cell=32")
    set_seed(config.get("seed", SEED))
    summary = build_grid_cache()
    print(f"Built {summary['n_images']} grids; dropped {summary['dropped_percent']:.2f}% of regions")


if __name__ == "__main__":
    main()
