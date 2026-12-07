"""Cache label-free Segment Anything regions: python -m src.sam_regions."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from .config import CACHE_DIR, HALF_SIZE, RESULTS_DIR, ROOT, SEED, set_seed
from .data import load_rgb


CHECKPOINTS = {
    "sam1": r"C:\ml\me52042\models\sam_vit_b_01ec64.pth",
    "sam2": r"C:\ml\me52042\models\sam2.1_hiera_small.pt",
}
THRESHOLDS = (
    "pred_iou_thresh", "stability_score_thresh", "stability_score_offset",
    "points_per_side", "min_mask_region_area",
)
LOG_FIELDS = (
    "iid", "seconds", "n_masks_raw", "n_regions", "coverage_before_fill",
    "peak_gpu_mb",
)


def masks_to_regions(masks):
    """Resolve overlaps, fill gaps by nearest region, and compact region ids.

    Area ordering uses the original full-resolution masks, as in the pilot.
    Coverage is measured after nearest-neighbour downsampling, before filling.
    """
    region_map = np.full((HALF_SIZE[1], HALF_SIZE[0]), -1, dtype=np.int32)
    for region_id, mask in enumerate(
        sorted(masks, key=lambda mask: mask["area"], reverse=True)
    ):
        segmentation = cv2.resize(
            np.asarray(mask["segmentation"], dtype=np.uint8),
            HALF_SIZE, interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        # Largest first: the smallest overlapping mask wins each pixel.
        region_map[segmentation] = region_id

    covered = region_map >= 0
    coverage = float(covered.mean())
    if not covered.any():
        # Also handles masks that vanish when downsampled.
        region_map.fill(0)
    elif not covered.all():
        nearest = distance_transform_edt(
            ~covered, return_distances=False, return_indices=True,
        )
        region_map[~covered] = region_map[tuple(nearest[:, ~covered])]

    # Some masks vanish or are completely overwritten: remove unused ids.
    _, compact = np.unique(region_map, return_inverse=True)
    return compact.reshape(region_map.shape).astype(np.int32), coverage


def build_generator(model_name, settings, device):
    """Load only the selected frozen pretrained model (transfer learning)."""
    thresholds = {key: settings[key] for key in THRESHOLDS}
    if model_name == "sam1":
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

        model = sam_model_registry["vit_b"](checkpoint=CHECKPOINTS[model_name])
        model.to(device).eval()
        return SamAutomaticMaskGenerator(model, **thresholds)

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_s.yaml", CHECKPOINTS[model_name], device=device,
    )
    model.eval()
    return SAM2AutomaticMaskGenerator(model, use_m2m=True, **thresholds)


def select_iids(args):
    """Use the shared frozen-split helper; never load ground-truth labels."""
    from .regions import load_split

    split_lookup = load_split()
    if args.iids_file is not None:
        # One iid per line; blank lines and # comments are allowed.
        requested = [line.split("#", 1)[0].strip()
                     for line in args.iids_file.read_text(encoding="utf-8").splitlines()]
        iids = list(dict.fromkeys(iid for iid in requested if iid))
        unknown = [iid for iid in iids if iid not in split_lookup]
        if unknown:
            raise ValueError(f"Unknown image ids in {args.iids_file}: {unknown}")
    else:
        iids = sorted(iid for iid, (split_name, _) in split_lookup.items()
                      if args.split == "all" or split_name == args.split)
    # SAM sees no labels, so processing test images is allowed - no leakage
    # because no labels are used. This script computes no evaluation metrics.
    return iids if args.limit is None else iids[:args.limit]


def write_summary(log_path, summary_path, model_name, settings):
    """Summarise all logged images, including earlier resumed invocations."""
    rows = {}
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as stream:
            # A regenerated iid contributes only its latest measurement.
            rows = {row["iid"]: row for row in csv.DictReader(stream)}

    def mean(field):
        return float(np.mean([float(row[field]) for row in rows.values()])) if rows else None

    summary = {
        "model": model_name,
        "checkpoint": CHECKPOINTS[model_name],
        "settings": settings,
        "n_images": len(rows),
        "scope": "All unique images in the CSV log; latest measurement per iid",
        "mean_seconds_per_image": mean("seconds"),
        "mean_n_masks_raw": mean("n_masks_raw"),
        "mean_n_regions": mean("n_regions"),
        "mean_coverage_before_fill": mean("coverage_before_fill"),
        "peak_gpu_mb": max((float(row["peak_gpu_mb"]) for row in rows.values()), default=0.0),
        "timing": "Synchronized generate() only, includes first-image warm-up",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sam_regions.yaml")
    parser.add_argument("--model", choices=("sam1", "sam2"), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--iids-file", type=Path)
    selection.add_argument("--split", choices=("train", "val", "test", "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")

    with args.config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    set_seed(settings.get("seed", SEED))
    iids = select_iids(args)
    # Match the cache's storage rule: large arrays must stay outside OneDrive.
    if "onedrive" in str(CACHE_DIR).lower() or CACHE_DIR.is_relative_to(ROOT.parent):
        raise ValueError("ME52042_CACHE must be outside OneDrive and the project")
    output_dir = CACHE_DIR / "regions" / args.model
    pending = [iid for iid in iids if not (output_dir / f"{iid}.npz").exists()]
    result_dir = RESULTS_DIR / "regions"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / f"{args.model}_log.csv"
    summary_path = result_dir / f"{args.model}_summary.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{args.model}: {len(pending)} pending, {len(iids) - len(pending)} cached; {device}")

    if pending:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        generator = build_generator(args.model, settings, device)
        for iid in tqdm(pending, desc=args.model, disable=None):
            rgb = load_rgb(iid)  # Full-resolution RGB; SAM resizes internally.
            with torch.inference_mode():
                if device == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                masks = generator.generate(rgb)
                if device == "cuda":
                    torch.cuda.synchronize()
                seconds = perf_counter() - start
            region_map, coverage = masks_to_regions(masks)
            # Write to a temporary archive, so interruption cannot leave an
            # incomplete final .npz that would be skipped on resume.
            destination = output_dir / f"{iid}.npz"
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary, region_map=region_map,
                n_masks_raw=np.int32(len(masks)),
                coverage_before_fill=np.float64(coverage),
            )
            temporary.replace(destination)
            row = dict(
                iid=iid, seconds=seconds, n_masks_raw=len(masks),
                n_regions=int(region_map.max()) + 1, coverage_before_fill=coverage,
                peak_gpu_mb=(torch.cuda.max_memory_allocated() / 1024 ** 2
                             if device == "cuda" else 0.0),
            )
            needs_header = not log_path.exists() or log_path.stat().st_size == 0
            with log_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
                if needs_header:
                    writer.writeheader()
                writer.writerow(row)
            write_summary(log_path, summary_path, args.model, settings)
    write_summary(log_path, summary_path, args.model, settings)


if __name__ == "__main__":
    main()
