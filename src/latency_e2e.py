"""End-to-end latency of every test pipeline (results/test_protocol.md, section 7).

Usage: python -m src.latency_e2e   (with no other GPU job running)

Batch 1; 5 warm-up and 60 timed TEST images; CUDA synchronised between stages.
One frame is JPEG on disk to full-resolution (544 x 1024) labels. Each
prediction is checked against the stored test-run result after timing.
"""

import os

os.environ["KERAS_BACKEND"] = "torch"

import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch

from .config import DATA_DIR, HALF_SIZE, RESULTS_DIR, SEED, set_seed
from .data import load_cache, load_full_label, load_rgb, pixel_mode
from .evaluate import confusion_matrix
from .features import region_features
from .region_eval import regions_to_pixels
from .regions import grid_region_map, load_split

CHECKPOINTS = Path(r"C:\ml\me52042\checkpoints")
N_WARMUP, N_TIMED = 5, 60
FULL = (1024, 544)  # OpenCV (width, height)
OUT = RESULTS_DIR / "latency"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    """Record wall time per named stage; CUDA is synchronised at each boundary."""

    def __init__(self):
        self.stages = {}

    def __call__(self, name, function, *args):
        sync()
        start = perf_counter()
        result = function(*args)
        sync()
        self.stages[name] = self.stages.get(name, 0.0) + (perf_counter() - start) * 1000
        return result


def half(rgb):
    return cv2.resize(rgb, HALF_SIZE, interpolation=cv2.INTER_AREA)


def paint(region_map, region_pred):
    """Region classes -> half-res pixels -> full-res labels (as in region_eval)."""
    return cv2.resize(regions_to_pixels(region_map, region_pred), FULL,
                      interpolation=cv2.INTER_NEAREST)


# Pipeline builders: each returns (stage-device notes, frame function).

def mode_pipeline():
    cache_iids, _, labels = load_cache()
    index = {iid: n for n, iid in enumerate(cache_iids)}
    train = [index[i] for i, (s, _) in load_split().items() if s == "train"]
    mode = cv2.resize(pixel_mode(labels, train), FULL, interpolation=cv2.INTER_NEAREST)

    def frame(iid, t):
        t("load", load_rgb, iid)  # Image is loaded but not used by this baseline.
        return t("predict", mode.copy)
    return {"load": "cpu", "predict": "cpu"}, frame


def sam2_encoder():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from .sam_features import DEFAULTS, valid_embedding_rows
    model = build_sam2(DEFAULTS["model_config"], DEFAULTS["checkpoint"], device="cuda")
    model.eval()
    model.requires_grad_(False)
    predictor = SAM2ImagePredictor(model)

    def encode(rgb):
        """As in sam_features.build_embeddings: float16 on the CPU."""
        with torch.inference_mode():
            predictor.set_image(rgb)
            embedding = predictor._features["image_embed"]
            rows = valid_embedding_rows(predictor, rgb.shape, embedding.shape[-2])
            return embedding[0, :, :rows, :].to(device="cpu", dtype=torch.float16).numpy()
    return encode


def sam1_generator():
    import yaml
    from .config import ROOT
    from .sam_regions import build_generator, masks_to_regions
    settings = yaml.safe_load((ROOT / "configs" / "sam_regions.yaml").read_text())
    generator = build_generator("sam1", settings, "cuda")

    def regions(rgb):
        with torch.inference_mode():
            masks = generator.generate(rgb)
        return masks_to_regions(masks)[0]
    return regions


def classical_pipeline(scheme, featset):
    from .sam_features import pooled_features
    model = joblib.load(CHECKPOINTS / "classical" / f"{scheme}_{featset}.joblib")
    grid = grid_region_map()
    regions = sam1_generator() if scheme == "sam1" else None
    encode = sam2_encoder() if featset == "sam2enc" else None

    def frame(iid, t):
        rgb = t("load", load_rgb, iid)
        region_map = t("regions", regions, rgb) if regions else grid
        if featset == "hand":
            X = t("features", lambda: region_features(half(rgb), region_map)[0])
        else:
            embedding = t("encoder", encode, rgb)
            X = t("pooling", pooled_features, embedding, region_map)
        labels = t("classifier", model.predict, X)
        return t("paint_back", paint, region_map, labels.astype(np.uint8))
    devices = {"load": "cpu", "classifier": "cpu (scikit-learn)", "paint_back": "cpu"}
    devices["regions"] = "gpu (SAM 1 AMG) + cpu (gap fill)" if regions else "none (fixed grid)"
    if featset == "hand":
        devices["features"] = "cpu (half-res resize + hand features)"
    else:
        devices.update(encoder="gpu (SAM 2.1 Hiera-S; SAM2_BUILD_CUDA=0)",
                       pooling="gpu (torch) + cpu transfer")
    return devices, frame


def cnn_pipeline(run):
    import keras
    from . import seg_model  # noqa: F401  Registers EncoderPreprocessing.
    from .predict_seg import half_logits, softmax
    model = keras.models.load_model(CHECKPOINTS / run / "best.keras", compile=False)

    def frame(iid, t):
        rgb = t("load", load_rgb, iid)

        def preprocess():
            x = np.zeros((1, 288, 512, 3), dtype=np.float32)
            x[0, :272] = half(rgb)
            return x
        x = t("preprocess", preprocess)
        probabilities = t("network", lambda: softmax(half_logits(model, x))[0])

        def upsample():
            full = cv2.resize(probabilities, FULL, interpolation=cv2.INTER_LINEAR)
            return (full[..., 1:].argmax(axis=-1) + 1).astype(np.uint8)
        return t("upsample_argmax", upsample)
    return {"load": "cpu", "preprocess": "cpu", "network": "gpu",
            "upsample_argmax": "cpu"}, frame


PIPELINES = {
    "mode_baseline": mode_pipeline,
    "grid32_hand": lambda: classical_pipeline("grid32", "hand"),
    "grid32_sam2enc": lambda: classical_pipeline("grid32", "sam2enc"),
    "sam1_hand": lambda: classical_pipeline("sam1", "hand"),
    "sam1_sam2enc": lambda: classical_pipeline("sam1", "sam2enc"),
    "seg_mnv2_tl_s42": lambda: cnn_pipeline("seg_mnv2_tl_s42"),        # median TL seed
    "seg_mnv2_scratch_s42": lambda: cnn_pipeline("seg_mnv2_scratch_s42"),  # median scratch seed
}


def choose_images():
    test = sorted(i for i, (s, _) in load_split().items() if s == "test")
    timed_positions = np.unique(np.linspace(0, len(test) - 1, N_TIMED).round().astype(int))
    timed = [test[p] for p in timed_positions]
    warmup = [i for i in test if i not in timed][:N_WARMUP]
    return warmup, timed


def main():
    set_seed(SEED)
    warmup, timed = choose_images()
    if len(timed) != N_TIMED:
        raise ValueError("Expected 60 distinct timed images")
    for iid in warmup + timed:  # Pre-read files: time decoding, not cold disk.
        (DATA_DIR / iid / "rgb.jpg").read_bytes()
    OUT.mkdir(parents=True, exist_ok=True)
    per_image, summary, devices_by_pipeline = [], [], {}
    for name, build in PIPELINES.items():
        devices, frame = build()
        devices_by_pipeline[name] = devices
        for iid in warmup:
            frame(iid, Timer())
        stored = json.loads((RESULTS_DIR / "test" / f"{name}_test.json").read_text())
        totals, matches = [], 0
        for iid in timed:
            timer = Timer()
            sync()
            start = perf_counter()
            labels = frame(iid, timer)
            sync()
            total = (perf_counter() - start) * 1000
            totals.append(total)
            # Outside the timed region: is this the prediction that was scored?
            same = np.array_equal(confusion_matrix(load_full_label(iid), labels),
                                  np.asarray(stored["per_image_confusions"][iid]))
            matches += same
            per_image.append({"pipeline": name, "iid": iid, "total_ms": total,
                              "matches_test_run": same,
                              **{f"{k}_ms": v for k, v in timer.stages.items()}})
        stage_names = list(dict.fromkeys(k for r in per_image if r["pipeline"] == name
                                         for k in r if k.endswith("_ms") and k != "total_ms"))
        row = {"pipeline": name, "n_timed": len(totals),
               "median_ms": float(np.median(totals)),
               "p95_ms": float(np.percentile(totals, 95)),
               "mean_ms": float(np.mean(totals)), "max_ms": float(np.max(totals)),
               "real_time_feasible": bool(np.percentile(totals, 95) <= 100),
               "images_matching_test_run": matches,
               **{f"median_{s}": float(np.median([r[s] for r in per_image
                                                    if r["pipeline"] == name]))
                  for s in stage_names}}
        summary.append(row)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
        del frame
        torch.cuda.empty_cache()
    for path, rows in (("e2e_per_image.csv", per_image), ("e2e_summary.csv", summary)):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "e2e_metadata.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(), "batch": 1,
        "warmup_iids": warmup, "timed_iids": timed,
        "frame": "JPEG on disk (pre-read into OS cache) -> full-res labels",
        "cuda_synchronised": "at every stage boundary and around each frame",
        "real_time_feasible_rule": "95th-percentile end-to-end time <= 100 ms",
        "sam2_build": "SAM2_BUILD_CUDA=0 (CUDA post-processing extension not built)",
        "power": "laptop on AC power, Windows 'Balanced' power plan (checked before the run)",
        "stage_devices": devices_by_pipeline}, indent=2) + "\n")


if __name__ == "__main__":
    main()
