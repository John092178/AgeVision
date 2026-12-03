# Age Estimation Project Report

## 1. Introduction

Facial age estimation is a fine-grained visual regression problem: predictions
must be accurate within a few years while appearance changes are gradual,
non-linear, and strongly affected by lighting, pose, image quality, and
demographics. This project builds a complete pipeline on UTKFace, from face
detection and cropping through classical and deep models to evaluation,
interpretability, and interactive demos.

The main contributions are:

- a reproducible data pipeline with face detection, cropping, and stratified
  splits;
- a classical HOG+LBP/SVR baseline;
- ResNet50 and EfficientNet-B0 models with direct-regression and DEX heads;
- evaluation with MAE, RMSE, cumulative scores, demographic subgroups,
  Grad-CAM, and top-error failure cases;
- resumable training, single-image/webcam inference, a Streamlit demo, and CPU
  unit tests.

## 2. Dataset and Preprocessing

UTKFace contains in-the-wild face images annotated with age, gender, and race.
After parsing, detection, and cropping, the processed manifest contains
**23,705** usable images with ages from 1 to 116.

| Stage | Count |
|---|---:|
| Usable processed images | 23,705 |
| Faces detected | 23,697 |
| — MediaPipe | 23,483 |
| — OpenCV DNN (YuNet) | 214 |
| Fallback resize (no detection) | 8 |

Each image is passed through a face detector, expanded by a 20% margin, and
saved as a square chip. Splits are stratified by age bin at 70/15/15:

| Split | Images | Age range | Images > 100 |
|---|---:|---:|---:|
| Train | 16,593 | 1–116 | 19 |
| Validation | 3,556 | 1–110 | 2 |
| Test | 3,556 | 1–100 | 0 |

Training uses random rotation (±15°), horizontal flip (p=0.5), random-resized
crop (0.85–1.0 scale), color jitter, and ImageNet normalization. Validation and
test use resize/center-crop and the same normalization. The age bins are
`0-10, 11-20, 21-30, 31-40, 41-50, 51-60, 60+`.

EDA figures: `report/figures/eda_age_distribution.png`,
`eda_demographics.png`, and `eda_sample_grid.png`.

## 3. Methodology

### 3.1 Classical baseline

The baseline resizes chips to 128 px and extracts HOG features (9
orientations, 16×16 pixels per cell, 2×2 cells per block) plus a 4×4 LBP grid
(radius 1, 8 points), giving a 1,924-dimensional descriptor. Features are
reduced with PCA to 256 components and regressed with an RBF-kernel SVR
(C=10, ε=0.1, γ=scale). Feature extraction took about 220 s and fitting about
134 s on the reference machine.

### 3.2 CNN models

Both backbones are initialized from ImageNet weights and followed by a shared
head: dropout (0.2) → fully connected 256 → ReLU → dropout (0.2) → output.

- **Regression head:** one output, trained with Huber loss (δ=2.0).
- **DEX head:** 101 logits for ages 0–100. The loss combines cross-entropy on
  the rounded age class with L1 loss on the expected age
  `E[age] = Σ p(a)·a`, weighted equally.

ResNet50 was trained first as a direct-regression model. ResNet50-DEX and
EfficientNet-B0-DEX use the same schedule and loss for a controlled comparison.

### 3.3 Training protocol

Training has two phases:

1. **Frozen warm-up (5 epochs):** backbone frozen, head trained at LR 3e-4.
2. **Fine-tuning (remaining epochs):** full network at LR 1e-4.

Both phases use AdamW (weight decay 1e-4), cosine annealing, batch size 32, and
automatic mixed precision on CUDA. Early stopping monitors validation MAE with
patience 6. Checkpoints store model, optimizer, scheduler, AMP scaler,
early-stopping state, and epoch so interrupted runs can resume. The reference
hardware was an NVIDIA RTX 2050 with 4 GB of VRAM.

### 3.4 Evaluation

Predictions are compared with ground truth using MAE, RMSE, and cumulative
score: `CS@k` is the percentage of samples with absolute error ≤ k years
(k = 5, 10). Metrics are also reported by age group, gender, and race. Grad-CAM
on the final convolutional block highlights image regions driving each
prediction, and the 20 largest test errors are saved with true and predicted
ages for qualitative analysis.

## 4. Results and Analysis

### 4.1 Overall test performance

| Model | MAE | RMSE | CS@5 | CS@10 |
|---|---:|---:|---:|---:|
| HOG+LBP + SVR (128 px) | 7.2438 | 10.0170 | 48.26% | 75.11% |
| ResNet50 regression, epoch 22 (224 px) | 4.7193 | **6.7534** | 64.45% | 88.10% |
| ResNet50-DEX, epoch 23 (224 px) | **4.5758** | 6.8001 | **67.46%** | **88.39%** |

The CNN reduces MAE by **2.52 years** (34.9%) and raises CS@5 by **16.2
percentage points** relative to the classical baseline. Part of the gap is
expected from the stronger representation; note that the baseline used 128 px
inputs while the CNN used 224 px (see Limitations).

The ResNet50 regression run reached its best validation MAE of **4.7994** at
epoch 22 (validation RMSE 7.0113, CS@5 65.30%, CS@10 86.98%). Training was
stopped at epoch 22 because the session was interrupted; the epoch-22
checkpoint is the accepted run-1 result rather than a completed 25-epoch run.

ResNet50-DEX completed all 25 epochs. Its best checkpoint was epoch 23
(validation MAE 4.6110, RMSE 6.9579, CS@5 67.52%, CS@10 87.85%) and improves
test MAE by **0.14 years** (3.0%) and CS@5 by **3.0 percentage points** over
regression, with essentially unchanged RMSE (6.8001 vs 6.7534). The DEX gain is
therefore concentrated in the near-correct predictions rather than in reducing
large outliers.

Test figures: `experiments/results/plots/resnet50_regression/` and
`experiments/results/plots/resnet50_dex/` (`pred_vs_true.png`,
`error_histogram.png`, `mae_by_age_group.png`, `gradcam_samples.png`).

### 4.2 Subgroup performance

ResNet50 regression, test split:

| Age group | n | MAE | RMSE | CS@5 | CS@10 |
|---|---:|---:|---:|---:|---:|
| 0–10 | 482 | 1.85 | 4.36 | 92.95% | 97.30% |
| 11–20 | 249 | 4.50 | 5.78 | 63.45% | 91.16% |
| 21–30 | 1,167 | 3.62 | 4.96 | 75.75% | 94.34% |
| 31–40 | 651 | 5.10 | 6.38 | 56.22% | 90.32% |
| 41–50 | 315 | 6.55 | 8.15 | 42.54% | 76.51% |
| 51–60 | 332 | 6.44 | 8.77 | 51.51% | 80.12% |
| 60+ | 360 | 8.40 | 10.94 | 36.39% | 66.94% |

| Group | n | MAE | RMSE | CS@5 | CS@10 |
|---|---:|---:|---:|---:|---:|
| Male | 1,872 | 5.03 | 7.12 | 61.43% | 86.32% |
| Female | 1,684 | 4.37 | 6.33 | 67.81% | 90.08% |
| White | 1,515 | 5.03 | 6.99 | 61.19% | 86.53% |
| Black | 703 | 5.36 | 7.32 | 58.89% | 84.78% |
| Asian | 479 | 3.60 | 5.85 | 76.41% | 92.48% |
| Indian | 623 | 4.53 | 6.42 | 65.33% | 89.89% |
| Others | 236 | 3.58 | 6.00 | 75.42% | 94.49% |

Error grows steadily with age: MAE is 1.85 years for children (0–10) and 8.40
years for 60+, where appearance cues are subtler and the training distribution
is thinner. Female faces have lower MAE than male faces (4.37 vs 5.03). Race
groups differ as well (Asian 3.60 and Others 3.58 vs Black 5.36 and White
5.03), though sample sizes and confounding with age distribution mean these
gaps should be read descriptively rather than causally.

ResNet50-DEX subgroup MAE alongside the regression model:

| Age group | n | Regression | DEX |
|---|---:|---:|---:|
| 0–10 | 482 | 1.85 | **1.63** |
| 11–20 | 249 | 4.50 | **4.09** |
| 21–30 | 1,167 | 3.62 | **2.92** |
| 31–40 | 651 | **5.10** | 5.29 |
| 41–50 | 315 | **6.55** | 7.28 |
| 51–60 | 332 | **6.44** | 6.84 |
| 60+ | 360 | **8.40** | 8.47 |

| Group | n | Regression | DEX |
|---|---:|---:|---:|
| Male | 1,872 | 5.03 | **4.87** |
| Female | 1,684 | 4.37 | **4.25** |
| White | 1,515 | 5.03 | **4.93** |
| Black | 703 | 5.36 | **5.22** |
| Asian | 479 | 3.60 | **3.42** |
| Indian | 623 | 4.53 | **4.35** |
| Others | 236 | 3.58 | **3.31** |

DEX improves MAE for every demographic group and for ages below 30, where the
regression model's errors are already small; it is slightly worse for ages
31–60 and essentially tied for 60+. This pattern is consistent with the DEX
objective sharpening predictions around the training distribution while not
fixing the sparse older tail.

### 4.3 Failure analysis

The top-20 test errors are visualized in
`report/figures/failure_cases_resnet50_regression.png`. The largest errors are
dominated by extreme ages and atypical appearance:

| True age | Predicted | Absolute error |
|---:|---:|---:|
| 80 | 22.9 | 57.1 |
| 1 | 56.9 | 55.9 |
| 92 | 57.4 | 34.6 |
| 77 | 43.6 | 33.4 |
| 76 | 43.1 | 32.9 |

These cases show the model regressing toward the adult mean when the face is
very young or very old, a typical consequence of imbalanced age data and the
difficulty of judging age from a single low-resolution chip. The failure grid
is a useful complement to aggregate metrics because it exposes systematic
direction of error, not just magnitude.

The DEX model shows the same qualitative failure mode
(`report/figures/failure_cases_resnet50_dex.png`): its largest errors include
true 80 → 21.8, 76 → 32.8, 45 → 87.0, and 67 → 30.7. DEX therefore improves
average accuracy without removing the extreme-age errors that dominate the
tail.

### 4.4 DEX and EfficientNet experiments

ResNet50-DEX and EfficientNet-B0-DEX use the same 25-epoch two-phase schedule,
AdamW settings, and LR schedule as the regression run, so the comparison
isolates the head and backbone. ResNet50-DEX completed training and is reported
above (MAE 4.5758, CS@5 67.46%); its evaluation artefacts are in
`experiments/results/resnet50_dex_eval.json` and
`experiments/results/plots/resnet50_dex/`. EfficientNet-B0-DEX results will be
added after that run completes; no numbers are reported for it until its
checkpoint and evaluation outputs exist.

### 4.5 Interactive demo

The Streamlit app (`app/streamlit_app.py`) loads a selected checkpoint, detects
faces, and displays the annotated image, predicted age, confidence, and
per-face boxes. It supports uploaded images and held-out test examples. See
`report/figures/app_streamlit_top.png` and
`report/figures/app_streamlit_results.png`.

## 5. Discussion

The CNN's advantage over HOG+LBP/SVR is consistent with the literature: learned
features capture identity-independent age cues that hand-crafted textures miss.
Within the CNN results, the age-group trend is the dominant error structure.
Young children are easiest, likely because facial proportions change rapidly
and are visually distinctive, while older adults are hardest because wrinkles,
skin tone, and hair changes are gradual and highly variable.

The subgroup gaps (gender and race) and the failure cases indicate that a
single global MAE hides meaningful variation. A deployed system should report
group-wise performance, calibrate or reweight under-represented groups, and
avoid high-stakes decisions based on a point estimate alone.

DEX is motivated by this uncertainty: instead of one scalar, it models a
distribution over ages whose expectation is the prediction. On the same split
and schedule, DEX lowers MAE from 4.72 to 4.58 and raises CS@5 from 64.45% to
67.46%, mainly by improving ages below 30 and all demographic groups; it does
not improve RMSE or the oldest group. The distributional objective therefore
helps typical cases but does not solve the sparse older tail.

## 6. Limitations

- **DEX age range is capped at 100.** The DEX head has 101 classes (0–100).
  Targets above 100 are clamped to class 100. The test split has no ages above
  100, but 19 training and 2 validation images do, so those samples are
  slightly mis-specified during training.
- **Double cropping.** The dataset chips were already cropped with a 20%
  margin during preprocessing; inference applies another 20% margin to the
  detected face box. This expands the effective context relative to the
  original annotation and can include extra background.
- **Resolution mismatch in the baseline comparison.** The classical baseline
  used 128 px inputs, while the CNNs used 224 px. The baseline/CNN gap therefore
  reflects both model capacity and input resolution.
- **Run 1 stopped at epoch 22.** Training was interrupted, so the reported
  ResNet50 regression result is the best epoch-22 checkpoint rather than a
  completed 25-epoch run or an early-stopped convergence point. The same
  schedule is used for the DEX runs.
- **Single split, no cross-validation.** All metrics come from one stratified
  70/15/15 split; run-to-run and split-to-split variance is not quantified.
- **Descriptive subgroup analysis.** Gender and race groups differ in size and
  age composition; the reported gaps are not causal effects.
- **Detection errors propagate.** Eight images had no detected face and were
  fallback-resized; detector failures or loose boxes can degrade downstream
  predictions.
- **Dataset scope.** UTKFace is relatively small, curated, and demographically
  imbalanced compared with real-world capture conditions, so absolute errors
  may not transfer to deployment.

## 7. Conclusion

This project delivers an end-to-end facial age estimation pipeline with a
reproducible data preparation stage, a classical baseline, ResNet50 regression
and DEX models, an EfficientNet configuration, resumable training, rich
evaluation, interpretability artefacts, inference tools, a demo app, and
tests. On the held-out test split, ResNet50 regression achieves MAE 4.72 years,
RMSE 6.75, CS@5 64.45%, and CS@10 88.10%, substantially outperforming the
HOG+LBP/SVR baseline (MAE 7.24). ResNet50-DEX improves MAE to 4.58 and CS@5 to
67.46% while leaving RMSE essentially unchanged. Errors concentrate at the age
extremes and vary across demographic groups. The EfficientNet-B0-DEX run,
evaluated under the same protocol, will complete the architectural comparison.

## 8. Reproducibility

```bash
pip install -r requirements.txt && pip install -e .
python -m agedet.data.parse_utkface --config configs/data.yaml
python -m agedet.data.preprocess --config configs/data.yaml
python -m agedet.data.splits --config configs/data.yaml

python -m agedet.models.baseline_svr --config configs/baseline.yaml
python -m agedet.training.train --config configs/resnet50.yaml
python -m agedet.training.evaluate --config configs/resnet50.yaml

pytest -q
```

Training and evaluation artefacts are written under `experiments/`; figures
used in this report are under `report/figures/` and
`experiments/results/plots/`.
