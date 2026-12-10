# Terrain classification on the Yamaha-CMU Off-Road dataset

Code for the ME52042 coursework report. It compares two kinds of method for labelling every pixel of an off-road camera image with a terrain class:

- **Classical pipelines (a 2×2 design).** Regions come from a 32×32 grid or from SAM 1 masks, and are described by either 93 hand-crafted features or frozen SAM 2.1 encoder features. Five classifiers are compared: logistic regression, LDA, random forest, SVM and MLP.
- **A U-Net** with a MobileNetV2 encoder, trained with transfer learning and from scratch.

All pipelines are evaluated on a split that keeps whole runs together, are timed end to end, and are converted to traversability cost maps.

## What was built here and what is pretrained

**Models built and trained here**

| Model | Code | What is original |
|---|---|---|
| U-Net trained from scratch (main end-to-end model) | `src/seg_model.py`, `src/train_seg.py`, `src/seg_data.py`, `configs/seg_mnv2_scratch.yaml` | Decoder, skip connections and full-resolution head; MobileNetV2 *architecture* with random weights (`pretrained: false`); class-weighted loss, augmentation and two-stage training loop |
| Region classifiers (logistic regression, LDA, random forest, RBF SVM, MLP) | `src/classical.py`, `configs/classical.yaml` | Fitted to labelled YCOR regions; run-grouped CV tuning, imbalance comparison (none, class weights, undersampling, SMOTE) and selection rule |
| Grid regions and 93 hand-crafted features | `src/regions.py`, `src/features.py` | Colour, texture and position descriptors designed here |

Also built here: the run-grouped split and data audit (`split.py`, `quality.py`, `eda.py`), metrics and checks (`evaluate.py`, `leakage_check.py`, `kfold_consistency.py`, `test_run.py`), latency timing (`latency_e2e.py`) and cost maps (`traversability.py`).

**Pretrained components, used unchanged as comparison points**

| Component | Used in | Role |
|---|---|---|
| SAM 1 ViT-B (Meta checkpoint) | `src/sam_regions.py` | Alternative region proposals to the grid; never retrained |
| SAM 2.1 Hiera-S image encoder (Meta checkpoint) | `src/sam_features.py` | Frozen feature extractor, compared with the hand-crafted features; the classifiers on top are trained here |
| ImageNet MobileNetV2 weights (Keras) | `configs/seg_mnv2_tl.yaml` | Initialises the encoder of the transfer-learning U-Net only, to test what pretraining adds over the scratch model |

Standard libraries provide the building blocks: scikit-learn and imbalanced-learn for the classifiers and SMOTE, Keras 3 for the network layers.

## Layout

| Path | Contents |
|---|---|
| `src/` | All code. Each module runs as `python -m src.<module>` |
| `configs/` | One YAML file per experiment (split, regions, features, classifiers, U-Nets) |
| `splits/split_v1.json` | The frozen train/validation/test split (753 / 162 / 161 images, by run) |
| `results/` | Metrics (CSV/JSON) for every run. `results/test_protocol.md` was fixed before the test set was used; `results/test/` holds the single test run |
| `figures/` | Report figures (PDF and 300 dpi PNG); captions in `figures/captions.md` |

## Setup

Python 3.12 on Windows with an NVIDIA GPU (developed on an RTX 4060 Laptop GPU, 8 GB).

```powershell
python -m venv C:\ml\me52042\venv
& 'C:\ml\me52042\venv\Scripts\Activate.ps1'
$env:SAM2_BUILD_CUDA = '0'
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
$env:KERAS_BACKEND = 'torch'                 # Keras 3 on the PyTorch backend
$env:ME52042_CACHE = 'C:\ml\me52042\cache'   # image, region and feature caches
```

`segment-anything` and `sam2` are installed from Meta's GitHub repositories at the revisions pinned in `requirements.txt`. Download the checkpoints into `C:\ml\me52042\models\`:

- `sam_vit_b_01ec64.pth`: <https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth>
- `sam2.1_hiera_small.pt`: <https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt>

The dataset ([theairlab.org/yamaha-offroad-dataset](https://theairlab.org/yamaha-offroad-dataset/), CC BY 4.0) must be at `../Data/Dataset - Yamaha-CMU Off-Road Dataset/yamaha_v0/`, relative to this folder.

## Reproduce

Run the steps in order. Each step reads only the outputs of earlier steps.

```powershell
# 1. Environment, cache, label check, split and data-quality audit
python -m src.environment
python -m src.data
python -m src.label_check
python -m src.split --config configs/split_v1.yaml      # verifies the frozen split
python -m src.quality
python -m src.eda
python -m src.baseline_mode                              # per-pixel mode baseline (VAL)

# 2. Regions and features
python -m src.regions --config configs/regions_grid32.yaml
python -m src.sam_regions --model sam1 --split all
python -m src.features --scheme grid32
python -m src.features --scheme sam1
python -m src.sam_features --scheme grid32
python -m src.sam_features --scheme sam1
python -m src.region_eval --scheme grid32 --split train --n-images 30   # region oracle

# 3. Classical branch: the 2x2 cells, dimensionality reduction, leakage check
python -m src.classical --scheme grid32 --featset hand    --config configs/classical.yaml
python -m src.classical --scheme grid32 --featset sam2enc --config configs/classical.yaml
python -m src.classical --scheme sam1   --featset hand    --config configs/classical.yaml
python -m src.classical --scheme sam1   --featset sam2enc --config configs/classical.yaml
python -m src.dimred --scheme grid32 --featset hand
python -m src.dimred --scheme grid32 --featset sam2enc --pca-only
python -m src.leakage_check

# 4. U-Nets: transfer learning and from scratch; repeat for seeds 43 and 44
python -m src.train_seg --config configs/seg_mnv2_tl.yaml --seed 42
python -m src.train_seg --config configs/seg_mnv2_scratch.yaml --seed 42
python -m src.train_seg --config configs/seg_r50_tl.yaml --seed 42      # ResNet50 check (VAL only)
#    stage-1 learning-rate comparison; repeat with 1e-4 and 1e-2
python -m src.train_seg --config configs/seg_mnv2_tl.yaml --seed 42 --override run_name=seg_mnv2_tl_lr1e-3 lr_stage1=1e-3 stage1_epochs=10 stage2_epochs=0
#    an interrupted run continues with:  python -m src.train_seg --resume <run_name>

# 5. Five-fold check and the single test run (after results/test_protocol.md)
python -m src.kfold_consistency --protocol-approved
python -m src.test_run --stage classical --final-test
python -m src.test_run --stage cnn --final-test
python -m src.test_run --stage compare --final-test
python -m src.latency_e2e

# 6. Tables and figures
python -m src.report_tables
python -m src.fig_pipeline
python -m src.fig_report_replots
python -m src.fig_curse
python -m src.fig_training --figure learning
python -m src.fig_training --figure lr
python -m src.fig_test_confusion
python -m src.fig_latency
python -m src.test_figures --figure costmaps
python -m src.test_figures --figure uncertainty
python -m src.test_figures --figure errors
```

`python -m src.evaluate` runs the metric sanity checks.

## Evaluation conventions

- **Classes:** 1–8 as released with YCOR. Void (0) is ignored in every loss and metric. `src/classes.py` checks every mask against the dataset palette.
- **Metrics:** per-class IoU, mIoU (classes absent from both ground truth and prediction are excluded; `miou_fixed8` counts them as 0 for comparison with the paper), macro-F1, and the unsafe fraction: the share of puddle, obstacle and low or high vegetation pixels predicted as trail or grass.
- **Confidence intervals:** 95%, from 2,000 bootstrap resamples of test images, plus a secondary resampling of the nine test runs. Paired resampling is used for the three differences fixed in the protocol.
- **Test set:** guarded by `--final-test` flags and used once, after `results/test_protocol.md` was committed.
