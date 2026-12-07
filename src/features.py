"""Hand-crafted features for grid cells or arbitrary masked regions.

Extraction keeps raw features. Fit transformations and standardisation on TRAIN
only, downstream. Rows always follow region ids 0..R-1, including void regions.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from joblib import Parallel, delayed
from scipy.ndimage import find_objects
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from tqdm import tqdm


CHANNELS = ("r", "g", "b", "h", "s", "v")
STATISTICS = ("mean", "std", "var", "min", "max", "range", "skew",
              "kurtosis", "rms")
GLCM_PROPERTIES = ("contrast", "homogeneity", "energy", "correlation")
NAMES = (
    [f"stat_{channel}_{stat}" for channel in CHANNELS for stat in STATISTICS]
    + [f"fft_psd_band_{band}" for band in range(8)]
    + [f"fft_{name}" for name in ("centroid", "bandwidth", "entropy",
                                  "flatness", "dominant_frequency", "rolloff85")]
    + [f"lbp_bin_{bin_id}" for bin_id in range(10)]
    + [f"glcm_{prop}_d{distance}" for distance in (1, 2)
       for prop in GLCM_PROPERTIES]
    + ["inter_excess_green_mean", "inter_chromaticity_r_mean",
       "inter_chromaticity_g_mean", "inter_chromaticity_b_mean"]
    + ["pos_centroid_row", "pos_centroid_col", "pos_log_area"]
)

# Radial frequency is in cycles per resized pixel, including diagonal frequencies.
_FREQUENCIES = np.fft.fftfreq(32)
_RADIUS = np.hypot(_FREQUENCIES[:, None], _FREQUENCIES[None, :]).ravel()
_RADIAL_ORDER = np.argsort(_RADIUS)
_BANDS = np.minimum((_RADIUS / np.sqrt(0.5) * 8).astype(int), 7)


def _statistics(pixels):
    """Time-domain descriptors on a masked pixel window (population moments)."""
    pixels = pixels.astype(np.float64)
    mean = pixels.mean(axis=0)
    centred = pixels - mean
    variance = np.mean(centred ** 2, axis=0)
    std = np.sqrt(variance)
    skew = np.zeros(pixels.shape[1])
    kurtosis = np.zeros(pixels.shape[1])
    varying = variance > 0
    # Standardised central moments avoid unstable division by tiny variances.
    z = centred[:, varying] / std[varying]
    skew[varying] = np.mean(z ** 3, axis=0)
    kurtosis[varying] = np.mean(z ** 4, axis=0) - 3.0  # Fisher excess kurtosis.
    minimum, maximum = pixels.min(axis=0), pixels.max(axis=0)
    rms = np.sqrt(np.mean(pixels ** 2, axis=0))
    return np.stack((mean, std, variance, minimum, maximum, maximum - minimum,
                     skew, kurtosis, rms), axis=1).ravel()


def _frequency_features(crop):
    """Frequency-domain descriptors from the 2-D FFT, retaining DC power."""
    # Divide by pixel count before squaring so PSD scale is independent of size.
    power = (np.abs(np.fft.fft2(crop) / crop.size) ** 2).ravel()
    radial_psd = [power[_BANDS == band].mean() for band in range(8)]
    total = power.sum()
    if total == 0:
        return radial_psd + [0.0] * 6
    probability = power / total
    centroid = np.sum(_RADIUS * probability)
    bandwidth = np.sqrt(np.sum((_RADIUS - centroid) ** 2 * probability))
    nonzero = probability > 0
    entropy = -np.sum(probability[nonzero] * np.log(probability[nonzero]))
    # A spectrum with any zero bin has geometric mean (and flatness) zero.
    flatness = (np.exp(np.mean(np.log(power))) / power.mean()
                if np.all(power > 0) else 0.0)
    dominant = _RADIUS[np.argmax(power)]
    cumulative = np.cumsum(probability[_RADIAL_ORDER])
    rolloff_index = min(np.searchsorted(cumulative, 0.85), len(power) - 1)
    rolloff = _RADIUS[_RADIAL_ORDER[rolloff_index]]
    return radial_psd + [centroid, bandwidth, entropy, flatness, dominant, rolloff]


def region_features(image_uint8_rgb, region_map):
    """Return (float32 (R, 93), names) for dense region ids 0..R-1.

    RGB is 0..255; OpenCV uint8 HSV uses H=0..179 and S,V=0..255.
    Centroids divide by max(height-1, 1) / max(width-1, 1); log area is
    natural log of pixel count. Black pixels have chromaticity (0, 0, 0).
    """
    image = np.asarray(image_uint8_rgb)
    regions = np.asarray(region_map)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be uint8 RGB with shape (H, W, 3)")
    if regions.shape != image.shape[:2] or regions.size == 0:
        raise ValueError("region_map must be nonempty and match the image shape")
    if not np.issubdtype(regions.dtype, np.integer) or regions.min() < 0:
        raise ValueError("region ids must be nonnegative integers")
    count = int(regions.max()) + 1
    if count > regions.size or not np.all(np.bincount(regions.ravel(), minlength=count)):
        raise ValueError("region ids must be dense: 0..R-1")
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = regions.shape
    features = np.empty((count, len(NAMES)), dtype=np.float32)

    # find_objects scans once for bounding boxes, avoiding R full-image scans.
    boxes = find_objects(regions.astype(np.int64) + 1, max_label=count)
    for region_id, box in enumerate(boxes):
        mask = regions[box] == region_id
        rgb_pixels = image[box][mask].astype(np.float64)
        hsv_pixels = hsv[box][mask]
        values = _statistics(np.concatenate((rgb_pixels, hsv_pixels), axis=1)).tolist()

        # FFT / GLCM need a full rectangle. Fill pixels outside the irregular
        # mask with the region mean grey, avoiding artificial black boundaries.
        grey_crop = grey[box].astype(np.float64)
        grey_crop[~mask] = grey_crop[mask].mean()
        crop = cv2.resize(grey_crop, (32, 32), interpolation=cv2.INTER_AREA)
        values.extend(_frequency_features(crop))
        texture = np.clip(np.rint(crop), 0, 255).astype(np.uint8)
        lbp = local_binary_pattern(texture, P=8, R=1, method="uniform")
        histogram = np.bincount(lbp.astype(int).ravel(), minlength=10)
        values.extend(histogram / histogram.sum())
        glcm = graycomatrix(texture // 8, distances=[1, 2],
                           angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                           levels=32, symmetric=True, normed=True)
        properties = {prop: graycoprops(glcm, prop).mean(axis=1)
                      for prop in GLCM_PROPERTIES}
        for distance_index in range(2):
            values.extend(properties[prop][distance_index] for prop in GLCM_PROPERTIES)

        # Interaction terms, computed only from the region's actual pixels.
        red, green, blue = rgb_pixels.T
        values.append(np.mean(2 * green - red - blue))
        intensity = rgb_pixels.sum(axis=1, keepdims=True)
        chromaticity = np.divide(rgb_pixels, intensity, out=np.zeros_like(rgb_pixels),
                                 where=intensity > 0)
        values.extend(chromaticity.mean(axis=0))
        rows, cols = np.nonzero(mask)
        values.extend(((rows.mean() + box[0].start) / max(height - 1, 1),
                       (cols.mean() + box[1].start) / max(width - 1, 1),
                       np.log(len(rows))))
        features[region_id] = values

    assert np.isfinite(features).all(), "Nonfinite hand-crafted features"
    return features, list(NAMES)


def skewness_report(X, names):
    """Return {feature_name: population skewness}; constants / tiny samples -> 0.

    Call on TRAIN rows when choosing transformations, to avoid data leakage.
    This helper reports skewness without changing or standardising X.
    """
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("X columns must match names")
    if not np.isfinite(matrix).all():
        raise ValueError("X must be finite")
    if matrix.shape[0] == 0:
        return dict.fromkeys(names, 0.0)
    centred = matrix - matrix.mean(axis=0)
    std = np.sqrt(np.mean(centred ** 2, axis=0))
    skew = np.zeros(matrix.shape[1])
    varying = std > 0
    skew[varying] = np.mean((centred[:, varying] / std[varying]) ** 3, axis=0)
    return dict(zip(names, skew.tolist()))


def _image_features(scheme, iid, image, label, split_info):
    # Lazy import keeps feature extraction usable without the region module.
    from .regions import load_region_map, region_table

    region_map = load_region_map(scheme, iid)
    X, names = region_features(image, region_map)
    table = region_table(region_map, label)
    region_ids = np.asarray(table["region_id"])
    if not np.array_equal(np.sort(region_ids), np.arange(len(X))):
        raise ValueError(f"region_table ids disagree with region_map for {iid}")
    order = np.argsort(region_ids)
    split_name, run_id = split_info
    n = len(X)
    return {
        "X": X, "iid": np.full(n, iid),
        "region_id": region_ids[order].astype(np.int32),
        "label": np.asarray(table["majority"])[order].astype(np.uint8),
        **{key: np.asarray(table[key])[order].astype(np.float32)
           for key in ("purity", "void_frac", "area")},
        "split": np.full(n, split_name),
        "run_id": np.full(n, run_id, dtype=np.int32),
    }


def main():
    from .config import CACHE_DIR, ROOT, SEED, set_seed
    from .data import load_cache
    from .regions import load_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", required=True, choices=("grid32", "sam1", "sam2"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/features_hand.yaml")
    parser.add_argument("--limit", type=int, help="Extract the first N cached images")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    n_jobs = int(config.get("n_jobs", 6))
    if n_jobs == 0:
        parser.error("n_jobs must not be zero")
    set_seed(int(config.get("seed", SEED)))
    iids, images, labels = load_cache()
    split = load_split()
    selected = [str(iid) for iid in iids[:args.limit]]
    if not selected:
        raise ValueError("No images selected")
    missing = [iid for iid in selected if iid not in split]
    if missing:
        raise ValueError(f"Image ids missing from frozen split: {missing[:5]}")
    # Extraction includes all splits, but never trains or scores any split.
    results = Parallel(n_jobs=n_jobs)(
        delayed(_image_features)(args.scheme, iid, images[index], labels[index], split[iid])
        for index, iid in enumerate(tqdm(selected, desc="Hand features", disable=None))
    )
    arrays = {key: np.concatenate([result[key] for result in results], axis=0)
              for key in results[0]}
    arrays["names"] = np.asarray(NAMES, dtype=str)
    assert np.isfinite(arrays["X"]).all(), "Nonfinite feature cache"
    output = CACHE_DIR / "features" / f"{args.scheme}_hand.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print(f"Saved {arrays['X'].shape[0]} regions, {len(NAMES)} features to {output}")
    if args.limit is not None:
        print("Limited cache: rerun without --limit before downstream experiments.")


if __name__ == "__main__":
    main()
