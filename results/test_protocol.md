# Test protocol (fixed 2026-12-01, before the test run)

Written 2026-12-01, before any model has scored the split_v1 TEST set.
Once approved, this file is committed **before** the test set is touched and is not changed afterwards.

## 1. Test set

- split_v1 TEST, frozen 2026-11-03 (tag `v0.1-split`): **161 images in 9 whole runs** (run ids 1, 6, 10, 20, 22, 26, 31, 36, 38).
- Full resolution (1024×544), void ground truth ignored.
- The test set is scored **once**. No re-runs after seeing results, unless there is a bug. A bug is logged, fixed and re-run, and **both** outcomes are recorded in `results_log.md`.

## 2. Models going to test

| # | Model | What is tested | Fitted / selected |
|---|---|---|---|
| 1 | Per-pixel mode baseline | TRAIN per-pixel mode map | as in `results/baselines_val.json` |
| 2 | grid32 + hand | **MLP**, no reweighting (rule pick) | `checkpoints/classical/grid32_hand.joblib` |
| 3 | grid32 + SAM2enc | **SVC**, no reweighting (rule pick) | `checkpoints/classical/grid32_sam2enc.joblib` |
| 4 | SAM 1 + hand | **MLP**, no reweighting (rule pick) | `checkpoints/classical/sam1_hand.joblib` |
| 5 | SAM 1 + SAM2enc | **SVC**, class-balanced weights (rule pick) | `checkpoints/classical/sam1_sam2enc.joblib` |
| 6 | MobileNetV2 U-Net, transfer learning | seeds 42, 43, 44 | `checkpoints/seg_mnv2_tl_s{seed}/best.keras` |
| 7 | MobileNetV2 U-Net, from scratch | every seed of 42, 43, 44 that has finished training | `checkpoints/seg_mnv2_scratch_s{seed}/best.keras` |

- Classical models are scored from the **saved checkpoints**, without refitting. (`src.classical --final-test` would re-run the whole search, so it is not used.)
- SHA-256 of the checkpoints existing at the time of writing (checked again before the test run):
  - `grid32_hand.joblib` 16c2d39b…ac9ed9
  - `grid32_sam2enc.joblib` 045ba4b0…dc1bc70
  - `sam1_hand.joblib` 78478776…d25a6
  - `sam1_sam2enc.joblib` 2fd5cd8c…29bf
  - `seg_mnv2_tl_s42/best.keras` d63265b8…7c51
  - Remaining CNN checkpoints: hashes recorded in `results/test/checkpoint_hashes.txt` once their training finishes, before the test run.
- Nothing else goes to test: no RF reference model, no other classifier or imbalance variant, no ResNet50.

## 3. Selection rules (fixed before test)

**Classical classifier, per 2×2 cell:** best TRAIN run-grouped 5-fold CV macro-F1 across LR, LDA, RF, SVC and MLP. The imbalance method (none / balanced / undersample / SMOTE) is then chosen by the same CV criterion for that classifier.

- For grid32 + hand, **RF has the highest VAL mIoU (0.355) while the rule picks MLP (VAL 0.341)**. Both VAL numbers are in `results_log.md`; only the rule's choice (MLP) goes to test.
- The rule pick is also not the VAL-best in two other cells: grid32 + SAM2enc (LR/LDA 0.411 vs SVC 0.406) and SAM 1 + SAM2enc (SVC without reweighting 0.457 vs balanced 0.447). The rule is unchanged.

**CNN checkpoint:** the epoch with the best validation mIoU, monitored during training (half resolution, the `best.keras` saved by `train_seg`). No other checkpoint is scored.

**"Median seed"** (for the confusion matrix and cost-map figures): the TL seed whose full-res **VAL** mIoU is the median of the three. It is chosen before test.

## 4. Metrics (every model)

- mIoU, NaN-aware (classes absent from both GT and prediction are undefined), plus **fixed-8 mIoU** (sum of IoUs / 8) for comparison with the paper
- macro-F1, pixel accuracy, per-class IoU (8 classes), unsafe fraction (fraction of non-traversable GT pixels predicted traversable; non-traversable = puddle, obstacle, low vegetation, high vegetation; traversable = smooth trail, grass, rough trail; sky is in neither, as in `src/classes.py`)
- Row-normalised confusion matrices for the two headline pipelines: SAM 1 + SAM2enc, and MobileNetV2 TL (median seed)
- For the CNNs: mean ± std over seeds of every metric above, plus each seed separately

## 5. Confidence intervals and comparisons

All resample counts are **2,000**. (The existing VAL CIs used 1,000, the `bootstrap_miou` default. The test run passes 2,000 explicitly.)

1. **Image-level bootstrap 95% CI** (percentile): resample the 161 test images with replacement and sum their confusion matrices.
2. **Run-level bootstrap 95% CI** (secondary): resample the **9 test runs** with replacement, taking all images of each drawn run. Reported beside the image-level CI for mIoU and for the paired differences.
3. **Paired bootstrap of the mIoU difference** (same resampled images, or runs, for both models in each resample), image- and run-level:
   - SAM 1 + SAM2enc − MobileNetV2 TL (median seed)
   - grid32: SAM2enc − hand
   - SAM 1: SAM2enc − hand

   If a difference's 95% CI contains 0, it is reported as **"no significant difference"**.
4. Code change: a run-level option and a paired-difference function are added to `src/evaluate.py`, kept small, with sanity tests. They are committed **before** the test run.

## 6. Secondary robustness analyses (not headline numbers)

**6a. Random-split leakage check, already run on VAL only:** `src/leakage_check.py`.

- grid32 + hand RF and SAM 1 + SAM2enc SVC (balanced), with the split_v1 hyperparameters.
- Session split vs a per-image random reshuffle of the 915 TRAIN+VAL images (753/162), seeds 42/43/44.
- split_v1 TEST is not used.

**6b. Run-grouped 5-fold consistency check:** `src/kfold_consistency.py --protocol-approved`.

- Pipelines: grid32 + hand MLP (the rule pick), grid32 + hand RF (reference), and SAM 1 + SAM2enc SVC (balanced).
- Folds: all 44 runs (1,076 images, **including split_v1 TEST images**), whole runs only, K = 5, balanced by image count. Seed 42, 200,000 random trials; every fold has ≥ 1 puddle image and ≥ 10 obstacle images.
- The fold assignment was computed on 1 Dec from GT label counts only. No model was involved, and the constraints are met:

| Fold | Runs | Images | Puddle imgs | Obstacle imgs |
|---|---|---|---|---|
| 0 | 6, 43 | 247 | 1 | 13 |
| 1 | 2, 4, 23, 28, 31, 38, 39, 41 | 209 | 4 | 42 |
| 2 | 0, 16, 18, 25, 26, 27, 32, 35, 36, 42 | 203 | 6 | 61 |
| 3 | 1, 3, 5, 8, 10, 11, 14, 15, 19, 20, 22 | 225 | 23 | 50 |
| 4 | 7, 9, 12, 13, 17, 21, 24, 29, 30, 33, 34, 37, 40 | 192 | 10 | 40 |

- Rotation 3/1/1: for fold k, TEST = fold k, VAL = fold k+1 (reserved, unused because the hyperparameters are fixed), TRAIN = the other three folds.
- Hyperparameters and preprocessing come from split_v1, with no re-tuning. The log transform and scaler are refitted on each fold's TRAIN rows; same per-class caps; seed 42.
- Reported per fold and as mean ± std: full-res mIoU, macro-F1, unsafe fraction, and train mIoU. Output: `results/kfold_consistency.csv`.
- Because it uses TEST images, it **runs only after this protocol is approved and committed** and before the test run.

## 7. Latency

- Hardware: RTX 4060 Laptop GPU, Legion. Batch 1, CUDA synchronised, no other GPU job running.
- Images: 5 warm-up test images (excluded), then **60 timed test images** evenly spaced through the sorted test iids.
- Reported per pipeline: **median and 95th-percentile** end-to-end ms/frame, from image load to full-resolution labels.
- Pipelines, all timed end-to-end:
  - mode baseline
  - grid32 + hand: features + log/scaling + classifier + paint-back
  - grid32 + SAM2enc: SAM 2.1 encoder + pooling + classifier + paint-back
  - SAM 1 + hand: SAM 1 automatic mask generator + gap fill + features + classifier + paint-back
  - SAM 1 + SAM2enc: SAM 1 AMG + gap fill + encoder + pooling + classifier + paint-back
  - MobileNetV2 TL and scratch (median seed of each): image load to full-res labels
- Per-stage breakdown for the SAM pipelines (region generation / encoder / pooling / classifier / paint-back) in `results/latency/`. Each stage is marked CPU or GPU; SAM 2 was installed with `SAM2_BUILD_CUDA=0`.
- **"Real-time feasible" = 95th-percentile end-to-end time ≤ 100 ms (10 Hz loop) on this GPU.** Accuracy is compared among the real-time-feasible pipelines as well as overall.
- Paper point for F7: dark-fcn [Maturana 2018], labelled "different split and GPU".

## 8. Cost-map images

- Rule fixed before looking: compute per-image NaN-aware mIoU of the **median-seed MobileNetV2 TL** model on the 161 test images. Take the images at the **10th, 50th and 90th percentiles** (nearest rank; ties broken by lower iid).
- Columns: RGB | GT | MobileNetV2 TL | SAM 1 + SAM2enc | cost map from each.
- Cost = 1 − reward, with the paper's rewards as in `src/classes.py` `REWARDS`: smooth trail 1, rough trail 1, grass 0.1, everything else 0. Colourbar: "Cost (0 = preferred, 1 = avoid)".

## 9. Bias/variance table

- For every headline model (rows 1–7 in §2), report full-res mIoU on TRAIN, VAL and TEST.
- Classical models are scored on all 753 TRAIN images, not only the capped training rows. CNNs use `predict_seg --split train`.
- CNNs: per seed, plus mean ± std.

## 10. Outputs and logging

- All test outputs go to `results/test/`, one JSON per model (with per-image confusions), plus `paired_differences.json` and `checkpoint_hashes.txt`.
- Every number goes into `results_log.md` (facts only). Then tag `v1.0-test` and push.
- SAM 1 coverage-before-fill on the TEST images is also logged.

## Approval

- [x] Approved on 2026-12-01.
- No changes were made to the protocol after approval, other than removing internal task labels for this public copy.
