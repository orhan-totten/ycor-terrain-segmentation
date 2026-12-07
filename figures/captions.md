# Figure captions

- **class_frequencies:** Full-resolution pixel percentages including void and percentages of images containing each class, with numeric bar labels.
- **quality_void:** Half-resolution per-image void percentages, void percentages in ten row bands, and mutually exclusive shares of all void pixels assigned to vehicle hood region, class-boundary strip or other void, in that order.
- **quality_redundancy:** Distributions of consecutive-image mean absolute grey differences at 64 x 34 pixels for within-run and across-gap pairs, with the horizontal axis displayed from 0 to 130.
- **mean_and_mode:** Mean RGB image and per-pixel mode over classes 1-8 across all half-resolution images, with a legend for classes 1-8.
- **class_hsv:** Sampled hue, saturation and value distributions for classes 1-8 with median markers; hue includes only pixels with saturation >= 0.1.
- **sample_overlays:** Six training images from six different runs selected by greedy coverage of classes 1-8 with lowest-iid tie-breaking, arranged as three rows of two RGB/45% overlay pairs with a class legend.
- **quality_boxplots:** Half-resolution mean grey brightness, RMS contrast and Laplacian variance, with 1.5-IQR whiskers and outlier markers.
- **label_check:** Five images selected by colour and class-composition diversity, shown with RGB images and 45% class-colour overlays.
- **run_boundaries:** Last frame of each contiguous iid run beside the first frame of the next run, with run indices and iid labels.
- **largest_run_strip:** Twelve evenly spaced RGB thumbnails from the largest contiguous iid run, with iid labels.
- **quality_outliers_sheet:** Up to twelve IQR-flagged images in iid order, labelled with the camera statistics that flagged them.
- **quality_puddle_sheet*:** All full-resolution puddle images sorted by descending puddle pixel fraction, with RGB/45% puddle-overlay pairs, iid, split and percentage labels, in pages of up to twelve pairs.
- **sam_pilot:** Four pilot RGB images beside ground-truth overlays and automatic-mask overlays from SAM 1 ViT-B and SAM 2.1 Hiera-S, with mask counts and pixel coverage.

Each figure is exported as a vector PDF and a 300 dpi PNG; pipeline figures use 17 cm width and review sheets may require multiple appendix pages.

- **`test_confusion_headline`**: Row-normalised confusion matrices on the split_v1 test set (161 images, full resolution, void ignored) for grid32 regions + frozen SAM 2.1 features with an SVM (left, test mIoU 0.471) and the U-Net (transfer learning), median seed 42 chosen by validation mIoU (right, test mIoU 0.472). Each row sums to 1 over predicted classes.

- **`latency_test_miou`**: Test mIoU against end-to-end time per frame (JPEG to full-resolution labels, batch 1, RTX 4060 Laptop GPU, log scale) for every test pipeline. Points are the median of 60 timed test images, and the right whisker reaches the 95th percentile. CNN accuracy is the mean over 3 seeds (vertical bar: std), with latency from the median seed. The dashed line is the paper's 10 Hz loop (100 ms); the shaded region is real-time feasible (95th percentile ≤ 100 ms). The hollow diamond is dark-fcn [2] (21 ms, mIoU 0.485): a published forward-pass time on a different GPU and split, drawn outside the shaded region with an arrow to its 21 ms value because it was not measured the same way.

- **`test_costmaps`**: Three test images chosen before viewing (10th, 50th and 90th percentile of per-image mIoU for the U-Net (transfer learning), median seed 42). Rows: RGB, ground truth, ground-truth cost, grid32 + SAM 2.1 features (SVM) prediction, U-Net prediction, and the cost from each model (cost = 1 − the paper's reward: smooth and rough trail 0, grass 0.9, all other classes 1; void has no label and is grey). The SAM 1 + SAM 2.1 features (SVM) version, with the same images and rows, is `test_costmaps_sam1` (appendix).
- **test_reliability**: Reliability diagram over all labelled test pixels for MobileNetV2 TL and from-scratch (median seeds): pixel accuracy against predicted-class probability in 15 bins, with each bin's share of pixels below and ECE in the legend.
- **test_entropy**: RGB, MobileNetV2 TL prediction and per-pixel predictive entropy (normalised by log 8) for the three cost-map test images.
- **test_worst_images**: The six test images with the lowest per-image mIoU for MobileNetV2 TL (median seed); misclassified labelled pixels are tinted cyan on the RGB, beside the ground truth and the prediction.
- **test_iou_vs_frequency**: Test IoU per class against the class's share of all TRAIN pixels (log scale) for five pipelines; CNN values are 3-seed means.

- **`curse_hand_vs_sam2enc`**: Validation region macro-F1 of a balanced logistic regression trained on the first k principal components (TRAIN-fitted PCA, log-scale x-axis) for 32×32-grid regions described by 93 hand-crafted features or 256 pooled SAM 2.1 features. Dotted lines mark the components needed for 95% of TRAIN variance (21 and 54).
- **`learning_curves_tl`**: Training and validation loss (top) and in-training half-resolution validation mIoU (bottom) for MobileNetV2 U-Net transfer learning with seeds 42, 43 and 44. The dotted line separates stage 1 (frozen encoder, lr 1e-3) from stage 2 (unfrozen, lr 1e-4); stars mark the checkpoint selected by best validation mIoU.
- **`leakage_check`**: Validation mIoU and unsafe fraction (mean ± std over 3 seeds) when the same 915 TRAIN+VAL images are split by whole runs (session split) or randomly per image, for grid32 + hand-crafted RF and SAM 1 + SAM 2.1 features SVC with fixed hyperparameters. Panels are stacked: mIoU (top), unsafe fraction (bottom). The split_v1 test set was not used.
- **`class_frequencies`**: Share of all pixels (left) and of images containing each class (right) over all 1,076 images; void is shown in white.
- **`quality_redundancy`**: Distribution of the mean absolute grey-level difference between consecutive frames (64×34 greyscale), within runs and across run boundaries, with dashed medians; the vertical axis is the percentage of pairs per grey level.

- **`pipeline`**: Study design. The 1,076 images are split by whole runs into TRAIN/VAL/TEST. The classical branch crosses two region schemes with two feature sets, chooses classifier and imbalance method by run-grouped CV on TRAIN, and paints region classes back to pixels. The CNN branch trains MobileNetV2 U-Nets with and without ImageNet transfer learning over 3 seeds. Every pipeline is scored once on TEST under a protocol fixed beforehand.
- **lr_comparison_tl_stage1**: Stage-1 training (frozen ImageNet MobileNetV2 encoder, 10 epochs, seed 42) at learning rates 1e-4, 1e-3 and 1e-2. Left: training (solid) and validation (dashed) loss; right: in-training half-resolution validation mIoU.
