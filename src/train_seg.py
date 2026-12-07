"""Two-stage U-Net training with Keras 3 on the torch backend.

Usage:
    python -m src.train_seg --config configs/seg_mnv2_tl.yaml --seed 42
    python -m src.train_seg --resume seg_mnv2_tl_s42

YAML values can be overridden as key=value with --override.
"""

import os

os.environ["KERAS_BACKEND"] = "torch"

import argparse
import csv
import json
import math
import subprocess
import time
import zipfile
from datetime import datetime, timezone

import keras
import numpy as np
import yaml

from .config import RESULTS_DIR, ROOT, SEED, set_seed
from .evaluate import confusion_matrix, metrics_from_confusion
from .predict_seg import CHECKPOINT_DIR, half_logits, predict_run, validate_run_name
from .seg_data import SegDataset
from .seg_model import build_unet, set_encoder_trainable


DEFAULTS = dict(batch_size=4, stage1_epochs=0, stage2_epochs=50,
                optimizer="adamw", lr_stage1=1e-3, lr_stage2=1e-4,
                weight_decay=1e-4, schedule="cosine", mixed_precision=False,
                early_stopping_patience=10, seed=SEED, pretrained=True,
                encoder="mobilenetv2")


def resolve_config(path, overrides=(), seed=None, epochs=None):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    config = {**DEFAULTS, **config}
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator or key not in {*DEFAULTS, "run_name"}:
            raise ValueError(f"Unknown or malformed override: {override}")
        config[key] = yaml.safe_load(value)
    if seed is not None:
        config["seed"] = seed
    validate_run_name(config.get("run_name"))
    if config["encoder"] not in ("mobilenetv2", "resnet50", "scratch_small"):
        raise ValueError("Unknown encoder")
    if config["optimizer"] not in ("adamw", "sgd", "sgd_momentum", "adam", "rmsprop"):
        raise ValueError("Unknown optimizer")
    if config["schedule"] not in ("cosine", "step", "constant"):
        raise ValueError("Unknown schedule")
    for key in ("batch_size", "stage1_epochs", "stage2_epochs",
                "early_stopping_patience", "seed"):
        if type(config[key]) is not int or config[key] < (1 if key == "batch_size" else 0):
            raise ValueError(f"{key} must be a valid nonnegative integer")
    for key in ("pretrained", "mixed_precision"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("lr_stage1", "lr_stage2", "weight_decay"):
        config[key] = float(config[key])  # Also accepts YAML's 1e-3 strings.
        if not math.isfinite(config[key]) or config[key] < 0 or (
                key != "weight_decay" and config[key] == 0):
            raise ValueError(f"Invalid {key}")
    if not config["pretrained"] or config["encoder"] == "scratch_small":
        if config["stage1_epochs"]:
            raise ValueError("Scratch training requires stage1_epochs=0")
    if epochs is not None:
        if epochs < 1:
            raise ValueError("--epochs must be positive")
        config["stage1_epochs"] = min(config["stage1_epochs"], epochs)
        config["stage2_epochs"] = min(config["stage2_epochs"],
                                      epochs - config["stage1_epochs"])
    if config["stage1_epochs"] + config["stage2_epochs"] < 1:
        raise ValueError("At least one training epoch is required")
    return config


def make_optimizer(config, lr):
    # Mini-batch gradient descent, momentum; Adam and RMSprop.
    constructors = {"adamw": keras.optimizers.AdamW, "sgd": keras.optimizers.SGD,
                    "sgd_momentum": keras.optimizers.SGD, "adam": keras.optimizers.Adam,
                    "rmsprop": keras.optimizers.RMSprop}
    kwargs = dict(learning_rate=lr, weight_decay=config["weight_decay"])
    if config["optimizer"] == "sgd_momentum":
        kwargs["momentum"] = 0.9
    return constructors[config["optimizer"]](**kwargs)


def stage_lr(kind, base_lr, epoch, length):
    if kind == "cosine":
        return base_lr * (1 + math.cos(math.pi * epoch / max(length, 1))) / 2
    if kind == "step":
        return base_lr * 0.1 ** min(3, (4 * epoch) // max(length, 1))
    return base_lr


class ValidationMiou(keras.callbacks.Callback):
    """Half-resolution VAL mIoU; runs before checkpoint/early-stopping callbacks."""

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def on_epoch_end(self, epoch, logs=None):
        matrix = np.zeros((9, 9), dtype=np.int64)
        for index in range(len(self.dataset)):
            x, y, _ = self.dataset[index]
            prediction = (half_logits(self.model, x)[..., 1:].argmax(axis=-1) + 1)
            matrix += confusion_matrix(y[:, :272], prediction)
        miou = metrics_from_confusion(matrix)["miou"]
        if miou is None or not np.isfinite(miou):
            raise ValueError("VAL mIoU is undefined; check validation labels")
        logs["val_miou"] = float(miou)
        print(f" - val_miou: {miou:.6f}")


HISTORY_FIELDS = ("epoch", "stage", "lr", "loss", "val_loss", "val_miou", "seconds",
                  "resumed")
STATE_MEMBER = "assets/resume_state.json"


def timestamp():
    # UTC timestamps remain unambiguous across sleep and clock changes.
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, state):
    # A replacement on the same filesystem leaves either the old or new file.
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_model(model, path, state=None):
    # Keras requires the temporary checkpoint to retain the .keras suffix.
    temporary = path.with_name(path.stem + ".tmp.keras")
    model.save(temporary)
    if state is not None:
        # Keep progress with its weights if interrupted between the two replacements.
        with zipfile.ZipFile(temporary, "a") as archive:
            archive.writestr(STATE_MEMBER, json.dumps(state, allow_nan=False))
    with temporary.open("r+b") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class BestCheckpoint(keras.callbacks.Callback):
    """One atomic best checkpoint, shared by both stages."""

    def __init__(self, path, best=None):
        super().__init__()
        self.path, self.best = path, best

    def on_epoch_end(self, epoch, logs=None):
        score = float(logs["val_miou"])
        if self.best is None or score > self.best:
            atomic_model(self.model, self.path)
            self.best = score


class ResumeEarlyStopping(keras.callbacks.EarlyStopping):
    """Restore after Keras resets its counters at the start of fit."""

    def __init__(self, state, patience):
        super().__init__(monitor="val_miou", mode="max", patience=patience)
        self.saved_best = state.get("early_stopping_best")
        self.saved_wait = state["early_stopping_wait"]

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        self.best, self.wait = self.saved_best, self.saved_wait


def append_history(path, row):
    # The checkpoint contains the row, so a kill before append can be repaired.
    with path.open("a", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=HISTORY_FIELDS).writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def recover_history(path, state):
    # Only append missing committed rows; never truncate an existing history.
    if not path.exists() or path.stat().st_size == 0:
        with path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=HISTORY_FIELDS).writeheader()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    completed = len(rows)
    committed = state.get("history_rows", [])
    if rows and tuple(rows[0]) != HISTORY_FIELDS:
        raise ValueError("History columns do not match this resumable run")
    for row in committed[completed:]:
        append_history(path, row)


class EpochState(keras.callbacks.Callback):
    """Commit progress only after validation, best checkpoint and early stopping."""

    def __init__(self, training, state, stage, epochs, best, early, run_dir,
                 last, resumed):
        super().__init__()
        self.training, self.state = training, state
        self.stage, self.epochs = stage, epochs
        self.best, self.early = best, early
        self.run_dir, self.last, self.resumed = run_dir, last, resumed
        self.offset = state["completed_total"] - state["epochs_done_in_stage"]

    def on_epoch_begin(self, epoch, logs=None):
        # Count across stages, including a stage ended early, for deterministic batches.
        self.training.set_epoch(self.offset + epoch)
        self.started = time.perf_counter()
        self.lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))

    def on_epoch_end(self, epoch, logs=None):
        completed = self.offset + epoch + 1
        row = dict(epoch=completed, stage=self.stage, lr=self.lr,
                   loss=logs.get("loss"), val_loss=logs.get("val_loss"),
                   val_miou=logs["val_miou"], seconds=time.perf_counter() - self.started,
                   resumed=int(self.resumed))
        self.state.update(stage=self.stage, epochs_done_in_stage=epoch + 1,
                          completed_total=completed, best_val_miou=self.best.best,
                          early_stopping_best=float(self.early.best),
                          early_stopping_wait=int(self.early.wait),
                          stage_complete=bool(self.model.stop_training or epoch + 1 == self.epochs),
                          timestamp=timestamp())
        self.state["history_rows"].append(row)
        # The checkpoint is authoritative if the process dies before JSON/history.
        atomic_model(self.model, self.last, self.state)
        atomic_json(self.run_dir / "state.json", self.state)
        append_history(self.run_dir / "history.csv", row)
        self.resumed = False


def train(config, resume=None):
    set_seed(config["seed"])
    keras.mixed_precision.set_global_policy(
        "mixed_float16" if config["mixed_precision"] else "float32")
    run = resume or f"{config['run_name']}_s{config['seed']}"
    run_dir = RESULTS_DIR / "runs" / run
    checkpoint = CHECKPOINT_DIR / run / "best.keras"
    # A repeated identifier must not leave old metrics beside a new partial run.
    last = checkpoint.with_name("last.keras")
    restoring = bool(resume and last.exists())
    if resume:
        state_path = run_dir / "state.json"
        state = (json.loads(state_path.read_text(encoding="utf-8"))
                 if state_path.exists() else None)
        if restoring and (state is None or not state["finished"]):
            with zipfile.ZipFile(last) as archive:
                saved = json.loads(archive.read(STATE_MEMBER))
            # JSON may contain newer resume timestamps but must match saved weights.
            if state is not None:
                saved.update(resumed_count=state["resumed_count"],
                             resume_timestamps=state["resume_timestamps"])
            state = saved
        if state is None or (not restoring and state["completed_total"]):
            raise FileNotFoundError(f"No recoverable last.keras for {run}")
        state["resumed_count"] += 1
        state["resume_timestamps"].append(timestamp())
        state["timestamp"] = timestamp()
        atomic_json(run_dir / "state.json", state)
        recover_history(run_dir / "history.csv", state)
        if state["finished"]:
            metrics_path = run_dir / "val_metrics.json"
            return (json.loads(metrics_path.read_text(encoding="utf-8"))
                    if metrics_path.exists() else predict_run(run, "val"))
    else:
        if run_dir.exists() or checkpoint.parent.exists():
            raise FileExistsError(
                f"Run {run} already exists; resume with: python -m src.train_seg --resume {run}")
        run_dir.mkdir(parents=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False),
                                             encoding="utf-8")
        try:
            git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            git_hash = "unknown"
        (run_dir / "git_hash.txt").write_text(git_hash + "\n", encoding="utf-8")
        state = dict(stage=1 if config["stage1_epochs"] else 2, epochs_done_in_stage=0,
                     completed_total=0, best_val_miou=None, early_stopping_best=None,
                     early_stopping_wait=0, stage_complete=False, finished=False,
                     timestamp=timestamp(), resumed_count=0, resume_timestamps=[],
                     history_rows=[])
        # An interruption during setup can restart from epoch zero.
        atomic_json(run_dir / "state.json", state)
        recover_history(run_dir / "history.csv", state)
    training = SegDataset("train", config["batch_size"], augment=True, seed=config["seed"])
    validation = SegDataset("val", config["batch_size"], augment=False, seed=config["seed"])
    if not len(training) or not len(validation):
        raise ValueError("TRAIN and VAL must both be nonempty")
    # Loading with compile=True restores optimizer slots as well as model weights.
    model = (keras.models.load_model(last, compile=True) if restoring else
             build_unet(encoder=config["encoder"], pretrained=config["pretrained"]))
    if config["mixed_precision"] and not restoring:
        # Leave the imported builder untouched; enforce float32 final logits.
        old_logits = model.get_layer("logits")
        logits = keras.layers.Conv2D.from_config({**old_logits.get_config(), "dtype": "float32"})
        model = keras.Model(model.inputs, logits(old_logits.input), name=model.name)
        logits.set_weights(old_logits.get_weights())
    best = BestCheckpoint(checkpoint, state["best_val_miou"])
    resumed = bool(resume)
    for stage, epochs, lr in ((1, config["stage1_epochs"], config["lr_stage1"]),
                              (2, config["stage2_epochs"], config["lr_stage2"])):
        if not epochs or stage < state["stage"]:
            continue
        if stage == state["stage"] and state["stage_complete"]:
            continue
        continuing = bool(restoring and stage == state["stage"])
        if stage != state["stage"]:
            # Early stopping is local to a stage; the best checkpoint spans both.
            state.update(stage=stage, epochs_done_in_stage=0, stage_complete=False,
                         early_stopping_best=None, early_stopping_wait=0)
        # Freeze encoder, train decoder, unfreeze, recompile, fine-tune.
        if not continuing:
            set_encoder_trainable(model, stage == 2)
            model.compile(optimizer=make_optimizer(config, lr),
                          loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
            # Epoch zero is recoverable too, including a fresh stage-2 optimizer.
            atomic_model(model, last, state)
            atomic_json(run_dir / "state.json", state)
        schedule = keras.callbacks.LearningRateScheduler(
            lambda epoch, current_lr, base=lr, length=epochs:
            stage_lr(config["schedule"], base, epoch, length))
        early = ResumeEarlyStopping(state, config["early_stopping_patience"])
        history = EpochState(training, state, stage, epochs, best, early,
                             run_dir, last, resumed)
        model.fit(training, validation_data=validation, epochs=epochs,
                  initial_epoch=state["epochs_done_in_stage"], shuffle=False,
                  callbacks=[schedule, ValidationMiou(validation), best, early, history])
        resumed = history.resumed
    # Training is finished even if the final evaluation is interrupted.
    state.update(finished=True, timestamp=timestamp())
    atomic_json(run_dir / "state.json", state)
    # Release training/optimizer GPU memory before loading the best checkpoint.
    del model, training, validation, best
    keras.backend.clear_session()
    return predict_run(run, "val")


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()
    if args.resume:
        validate_run_name(args.resume)
        if args.config is not None or args.seed is not None or args.epochs is not None or args.override:
            parser.error("--resume uses the saved config; do not pass config or overrides")
        config = resolve_config(RESULTS_DIR / "runs" / args.resume / "config.yaml")
        if args.resume != f"{config['run_name']}_s{config['seed']}":
            parser.error("Resume identifier does not match the saved run name and seed")
    else:
        if args.config is None:
            parser.error("--config is required unless --resume is used")
        config = resolve_config(args.config, args.override, args.seed, args.epochs)
    run = args.resume or f"{config['run_name']}_s{config['seed']}"
    try:
        metrics = train(config, args.resume)
    except KeyboardInterrupt:
        # Never save partially updated weights; redo the unfinished epoch on resume.
        state_path = RESULTS_DIR / "runs" / run / "state.json"
        completed = 0
        last = CHECKPOINT_DIR / run / "last.keras"
        if last.exists():
            with zipfile.ZipFile(last) as archive:
                saved = json.loads(archive.read(STATE_MEMBER))
            # Preserve resume counters and a finished flag already committed to JSON.
            if state_path.exists():
                metadata = json.loads(state_path.read_text(encoding="utf-8"))
                saved.update(resumed_count=metadata["resumed_count"],
                             resume_timestamps=metadata["resume_timestamps"],
                             finished=metadata["finished"])
            atomic_json(state_path, saved)
            recover_history(state_path.with_name("history.csv"), saved)
            completed = saved["completed_total"]
        print(f"Interrupted after epoch {completed}; resume with: python -m src.train_seg --resume {run}")
        raise SystemExit(130)
    print(f"Best full-resolution VAL mIoU: {metrics['miou']}")


if __name__ == "__main__":
    main()
