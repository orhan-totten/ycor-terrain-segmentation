"""Record installed key packages and verify the supplied CUDA environment."""

import json
import importlib
import os
import subprocess
import sys

# Keras must select its backend BEFORE the first keras import (Keras 3 API).
os.environ["KERAS_BACKEND"] = "torch"
import keras
import numpy as np
import torch

from .config import CACHE_DIR, RESULTS_DIR, ROOT, ensure_output_dirs, set_seed

KEY_PACKAGES = {
    "keras", "torch", "torchvision", "scikit-learn", "scikit-image", "imbalanced-learn",
    "scipy", "opencv-python", "numpy", "pandas", "matplotlib", "tqdm", "pyyaml", "pillow",
    "segmentation-models-pytorch", "albumentations",  # Documented fallback only.
}


def keras_gpu_check():
    """Transfer learning: load pretrained layers, freeze, train a new head."""
    if keras.backend.backend() != "torch" or not torch.cuda.is_available():
        raise RuntimeError("Keras torch backend and a CUDA GPU are required")
    encoder = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(288, 512, 3))
    encoder.trainable = False
    logits = keras.layers.Conv2D(9, 1)(encoder.output)
    model = keras.Model(encoder.input, logits)
    model.to("cuda")
    if not all(parameter.is_cuda for parameter in model.parameters()):
        raise RuntimeError("Keras model parameters were not placed on the GPU")
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(
                      from_logits=True, ignore_class=0))
    # Synthetic data only: one mini-batch tests backpropagation, not model quality.
    inputs = np.zeros((1, 288, 512, 3), dtype=np.float32)
    targets = np.ones((1, *model.output_shape[1:3]), dtype=np.int64)
    targets[:, 0, 0] = 0  # Exercise the missing-label (void) loss mask too.
    history = model.fit(inputs, targets, batch_size=1, epochs=1, verbose=0)
    loss = float(history.history["loss"][0])
    if not np.isfinite(loss):
        raise RuntimeError("Keras GPU fit produced a non-finite loss")
    torch.cuda.synchronize()
    return {"passed": True, "imagenet_weights_loaded": True, "fit_steps": 1, "loss": loss,
            "device": "cuda:0", "encoder_frozen": True,
            "loss_name": "SparseCategoricalCrossentropy(from_logits=True, ignore_class=0)"}


def main():
    ensure_output_dirs()
    # Confirm the ongoing installation has supplied the requested libraries.
    for module in ("torchvision", "sklearn", "skimage", "imblearn", "scipy", "cv2",
                   "numpy", "pandas", "matplotlib", "tqdm", "yaml", "PIL"):
        importlib.import_module(module)
    set_seed()
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    lines = sorted(line for line in freeze.splitlines()
                   if line.split("==")[0].lower().replace("_", "-") in KEY_PACKAGES)
    (ROOT / "requirements.txt").write_text(freeze.rstrip() + "\n")
    available = torch.cuda.is_available()
    result = {"python": sys.version, "executable": sys.executable,
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "keras": keras.__version__, "keras_backend": keras.backend.backend(),
              "cuda_available": available, "cache_dir": str(CACHE_DIR),
              "key_packages": lines, "gpu": None}
    if available:
        result["gpu"] = torch.cuda.get_device_name(0)
        result["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        # Exercise CUDA, rather than only checking the driver.
        assert (torch.ones(2, device="cuda") + 1).sum().item() == 4
    try:
        result["keras_gpu_check"] = keras_gpu_check()
    except Exception as error:
        result["keras_gpu_check"] = {"passed": False, "error": str(error)}
        raise
    finally:
        (RESULTS_DIR / "environment.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
