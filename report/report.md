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
- ResNet50 with direct-regression and DEX heads, and EfficientNet-B0 with a DEX
  head;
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
(C=10, ε=0.1, γ=scale). Feature extraction took 219.97 s and fitting 134.33 s
on the reference machine, a total of 354.30 s for one fit.

### 3.2 CNN models

Both backbones are initialized from ImageNet weights and followed by a shared
head: dropout (0.2) → fully connected 256 → ReLU → dropout (0.2) → output.

- **Regression head:** one output, trained with Huber loss (δ=2.0).
- **DEX head:** 101 logits for ages 0–100. The loss combines cross-entropy on
  the rounded age class with L1 loss on the expected age
  `E[age] = Σ p(a)·a`, weighted equally.

ResNet50 was trained first as a direct-regression model. ResNet50-DEX and
EfficientNet-B0-DEX use the same 25-epoch schedule and loss, so the head and
backbone comparisons are as controlled as the available runs allow.

### 3.3 Training protocol

Training has two phases:

1. **Frozen warm-up (5 epochs):** backbone frozen, head trained at LR 3e-4.
2. **Fine-tuning (remaining epochs):** full network at LR 1e-4.

Both phases use AdamW (weight decay 1e-4), cosine annealing, batch size 32, and
automatic mixed precision on CUDA. Early stopping monitors validation MAE with
patience 6. Checkpoints store model, optimizer, scheduler, AMP scaler,
early-stopping state, and epoch so interrupted runs can resume. The reference
hardware was an NVIDIA RTX 2050 with 4 GB of VRAM.

Run 1 (ResNet50 regression) was interrupted at epoch 22; its best checkpoint
was epoch 22. ResNet50-DEX and EfficientNet-B0-DEX completed all 25 epochs. All
reported results come from a **single seed** (42) and a single stratified split.

### 3.4 Evaluation

Predictions are compared with ground truth using MAE, RMSE, and cumulative
score: `CS@k` is the percentage of samples with absolute error ≤ k years
(k = 5, 10). Metrics are also reported by age group, gender, and race. Grad-CAM
on the final convolutional block highlights image regions driving each
prediction, and the 20 largest test errors are saved with true and predicted
ages for qualitative analysis.

### 3.5 Comparison protocol

The four-model comparison reads every test metric from the evaluation JSON files
and every training-time value from the per-epoch history CSVs. Average seconds
per epoch is the mean of the `seconds` column. The classical baseline has no
epochs, so its timing is the single-fit total (feature extraction + SVR fit).
CNN parameter counts are trainable parameters counted from the architectures;
the baseline count is the number of stored floating-point PCA/SVR values,
including support vectors, and is not directly comparable to neural weights.
The machine-readable table is `experiments/results/model_comparison.csv`; the
rendered table is `report/figures/model_comparison_table.png`.

## 4. Results and Analysis

### 4.1 Overall test performance

| Model | Params | s/epoch | MAE | RMSE | CS@5 | CS@10 | Best ep. |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG+LBP + SVR (128 px) | 4,713,496* | 354.3† | 7.2438 | 10.0170 | 48.26% | 75.11% | — |
| ResNet50 regression (224 px) | 24,032,833 | 128.19 | 4.7193 | **6.7534** | 64.45% | 88.10% | 22 |
| ResNet50-DEX (224 px) | 24,058,533 | 127.94 | **4.5758** | 6.8001 | **67.46%** | **88.39%** | 23 |
| EfficientNet-B0-DEX (224 px) | 4,361,441 | 86.92 | 4.6153 | 6.7577 | 66.70% | 87.82% | 22 |

\* Baseline count is fitted PCA/SVR floating-point values, including support
vectors; it is not directly comparable to neural weights.
† Baseline is a single fit (219.97 s feature extraction + 134.33 s SVR fit),
not an epoch average.

The CNNs reduce test MAE from 7.24 to 4.58–4.72 years, a 34.9–36.8% reduction
relative to the baseline. Part of this gap reflects stronger learned features;
it is also confounded by input resolution (128 px for the baseline, 224 px for
the CNNs). ResNet50-DEX has the best MAE and cumulative scores, while ResNet50
regression has the best RMSE (6.7534, ahead of EfficientNet-B0-DEX at 6.7577
and ResNet50-DEX at 6.8001).

Run 1 (ResNet50 regression) reached its best validation MAE of **4.7994** at
epoch 22 (validation RMSE 7.0113, CS@5 65.30%, CS@10 86.98%) and then stopped
because the session was interrupted. ResNet50-DEX completed all 25 epochs, with
its best validation MAE **4.6110** at epoch 23 (validation RMSE 6.9579, CS@5
67.52%, CS@10 87.85%). EfficientNet-B0-DEX completed all 25 epochs, with its
best validation MAE **4.6538** at epoch 22 (validation RMSE 6.9897, CS@5
66.82%, CS@10 88.05%).

All results come from a single seed; differences of a few hundredths of a year
should be treated as potentially noisy rather than as reliable rankings.

### 4.2 Subgroup performance

MAE by age group (years). The test split has 482 / 249 / 1,167 / 651 / 315 /
332 / 360 images in the seven groups.

| Model | 0–10 | 11–20 | 21–30 | 31–40 | 41–50 | 51–60 | 60+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG+LBP + SVR | 6.6399 | 7.8066 | 4.6164 | 5.8330 | 7.9584 | 10.1252 | 15.4492 |
| ResNet50 regression | 1.8496 | 4.5038 | 3.6172 | 5.1004 | 6.5499 | 6.4440 | 8.4019 |
| ResNet50-DEX | **1.6332** | **4.0881** | **2.9190** | 5.2917 | 7.2810 | 6.8432 | 8.4706 |
| EfficientNet-B0-DEX | 1.8446 | 5.0160 | 3.0910 | **5.2466** | **6.9937** | **6.7068** | **7.8372** |

MAE by gender and race (years). Counts: Male 1,872 / Female 1,684; White 1,515
/ Black 703 / Asian 479 / Indian 623 / Others 236.

| Model | Male | Female | White | Black | Asian | Indian | Others |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG+LBP + SVR | 7.3936 | 7.0774 | 8.2708 | 6.9903 | 5.7661 | 6.7065 | 5.8238 |
| ResNet50 regression | 5.0334 | 4.3702 | 5.0344 | 5.3581 | 3.5960 | 4.5276 | 3.5800 |
| ResNet50-DEX | **4.8689** | **4.2499** | **4.9306** | **5.2176** | 3.4214 | 4.3545 | 3.3125 |
| EfficientNet-B0-DEX | 4.9302 | 4.2651 | 5.0969 | 5.1394 | **3.2593** | **4.2892** | 3.5748 |

**Age-group pattern.** The three CNNs are most accurate for children aged
0–10 (MAE 1.63–1.85); the baseline is most accurate at 21–30 (4.62) and is
much worse at 0–10 (6.64). For every model, 11–20 is harder than 21–30, and
the maximum error is at 60+ (7.84–15.45). Error generally rises after 30, with
a dip at 51–60 for most models before the 60+ maximum. The 60+ weakness is
shared by all four models, including the best CNN (EfficientNet-B0-DEX,
7.8372). A plausible hypothesis is that older faces are under-represented and
that age cues such as wrinkles and skin changes are gradual and highly
variable; this is a hypothesis, not a causal finding.

**Gender and race gaps.** Every model has lower MAE for female than male faces
(gaps of 0.32–0.67 years), and lower MAE for Asian/Others than White/Black
faces. The ordering is consistent across models, but the groups differ in size
and age composition. Possible explanations include different age distributions,
sample sizes, image quality, and annotation effects; these are hypotheses, not
findings, and the gaps should not be read as causal or as a complete fairness
audit.

### 4.3 Failure analysis

The top-20 test errors are visualized for each CNN in
`report/figures/failure_cases_resnet50_regression.png`,
`failure_cases_resnet50_dex.png`, and `failure_cases_efficientnet_b0_dex.png`.
The largest errors are dominated by extreme ages and atypical appearance:

| Model | True age | Predicted | Absolute error |
|---|---:|---:|---:|
| ResNet50 regression | 80 | 22.9 | 57.1 |
| ResNet50 regression | 1 | 56.9 | 55.9 |
| ResNet50-DEX | 80 | 21.8 | 58.2 |
| ResNet50-DEX | 76 | 32.8 | 43.2 |
| EfficientNet-B0-DEX | 80 | 25.0 | 55.0 |
| EfficientNet-B0-DEX | 1 | 55.0 | 54.0 |

All three CNNs show the same qualitative failure mode: very old faces are
pulled toward the adult mean, and very young faces can be pushed upward. This
is consistent with an imbalanced age distribution and the difficulty of judging
extreme age from a single chip; it is a descriptive pattern, not a proven
mechanism. The failure grids complement aggregate metrics by exposing the
direction of errors, not just their magnitude.

### 4.4 Interactive demo

The Streamlit app (`app/streamlit_app.py`) loads a selected checkpoint, detects
faces, and displays the annotated image, predicted age, confidence, and
per-face boxes. It supports uploaded images and held-out test examples. See
`report/figures/app_streamlit_top.png` and
`report/figures/app_streamlit_results.png`.

## 5. Discussion

**Regression vs DEX on ResNet50 (same backbone).** DEX lowers test MAE from
4.7193 to 4.5758 (0.14 years, 3.0%) and raises CS@5 from 64.45% to 67.46%
(3.0 percentage points) and CS@10 from 88.10% to 88.39% (0.28 points), while
RMSE is essentially unchanged (6.8001 vs 6.7534). The gain is concentrated in
ages below 30: DEX improves 0–10 from 1.8496 to 1.6332, 11–20 from 4.5038 to
4.0881, and 21–30 from 3.6172 to 2.9190, but is slightly worse at 31–40
(5.2917 vs 5.1004), 41–50 (7.2810 vs 6.5499), 51–60 (6.8432 vs 6.4440), and
60+ (8.4706 vs 8.4019). A hypothesis is that the distributional objective
sharpens predictions around the dense part of the training distribution without
fixing the sparse older tail; this is not established causally.

**ResNet50-DEX vs EfficientNet-B0-DEX (same DEX head and schedule).**
EfficientNet-B0 has 4.36M parameters versus 24.06M for ResNet50 (5.5× smaller)
and averages 86.92 s per epoch versus 127.94 s (32% faster) on the reference
machine. Its test MAE is slightly higher (4.6153 vs 4.5758, +0.0395 years),
its RMSE is slightly lower (6.7577 vs 6.8001), and its CS@5/CS@10 are slightly
lower (66.70%/87.82% vs 67.46%/88.39%). EfficientNet is better at 31–40
(5.2466 vs 5.2917), 41–50 (6.9937 vs 7.2810), 51–60 (6.7068 vs 6.8432), and
60+ (7.8372 vs 8.4706), while ResNet50-DEX is better below 30. Because these
are single-seed results, the small overall metric differences may be noise;
the consistent efficiency advantage is the clearer finding. A hypothesis is
that the smaller model regularizes better on the older, sparser groups while
the larger model fits the dense younger groups better; this needs repeated
seeds to test.

**Age-group pattern and the 60+ weakness.** The three CNNs are easiest at
0–10, harder at 11–20, easier again at 21–30, then generally harder through
31–60, with the maximum at 60+. The baseline differs at the young end: it is
best at 21–30 and much worse at 0–10. The 60+ MAE is 15.4492 for the baseline,
8.4019 for ResNet50 regression, 8.4706 for ResNet50-DEX, and 7.8372 for
EfficientNet-B0-DEX. The persistence of the 60+ weakness across model families
and capacities suggests a data-distribution effect rather than a single
architecture defect, but that remains a hypothesis.

**Gender and race gaps.** Female faces have lower MAE than male faces for every
model, and Asian/Others have lower MAE than White/Black for every model. The
gaps are consistent in direction but vary in size; for example, the male–female
gap is 0.32 years for the baseline, 0.66 for ResNet50 regression, 0.62 for
ResNet50-DEX, and 0.67 for EfficientNet-B0-DEX. These are descriptive subgroup
results. Candidate explanations—age-composition differences, sample size,
image quality, and annotation bias—are hypotheses only, and causal claims would
require controlled analysis beyond this single split.

**Evidence strength.** Every result comes from one seed and one stratified
split. Small differences, including the ResNet50-DEX vs EfficientNet-B0-DEX
ordering, may be noise. Run 1 stopped at epoch 22, so its comparison with the
25-epoch DEX runs is not a fully matched training budget.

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
  completed 25-epoch run or an early-stopped convergence point. The DEX runs
  completed 25 epochs, so training budgets are not perfectly matched.
- **Single seed and single split.** All metrics come from one stratified
  70/15/15 split and seed 42. Run-to-run and split-to-split variance is not
  quantified, and small differences may be noise.
- **Descriptive subgroup analysis.** Gender and race groups differ in size and
  age composition; the reported gaps are not causal effects and do not
  constitute a fairness audit.
- **Baseline parameter and timing caveat.** The baseline “parameter” count
  includes stored PCA/SVR values and support vectors, not neural weights, and
  its timing is a single fit rather than a per-epoch average. These values are
  not directly comparable to the CNN columns.
- **Detection errors propagate.** Eight images had no detected face and were
  fallback-resized; detector failures or loose boxes can degrade downstream
  predictions.
- **Dataset scope.** UTKFace is relatively small, curated, and demographically
  imbalanced compared with real-world capture conditions, so absolute errors
  may not transfer to deployment.

## 7. Conclusion

This project delivers an end-to-end facial age estimation pipeline with a
reproducible data preparation stage, a classical baseline, ResNet50 regression
and DEX models, an EfficientNet-B0 DEX model, resumable training, rich
evaluation, interpretability artefacts, inference tools, a demo app, and
tests. On the held-out test split, all CNNs substantially outperform the
HOG+LBP/SVR baseline (MAE 7.2438). ResNet50-DEX has the best MAE (4.5758) and
cumulative scores (CS@5 67.46%, CS@10 88.39%), while ResNet50 regression has
the best RMSE (6.7534). EfficientNet-B0-DEX is within 0.04 MAE years of
ResNet50-DEX while being 5.5× smaller and 32% faster per epoch, making it the
more practical model if that small difference is confirmed to be noise.

All models share the 60+ weakness and show descriptive gender and race gaps.
Because every result comes from a single seed and split, and run 1 stopped at
epoch 22, the rankings should be treated as provisional; repeated seeds and
targeted analysis of the older and under-represented groups are the natural
next steps.

## 8. Reproducibility

```bash
pip install -r requirements.txt && pip install -e .
python -m agedet.data.parse_utkface --config configs/data.yaml
python -m agedet.data.preprocess --config configs/data.yaml
python -m agedet.data.splits --config configs/data.yaml

python -m agedet.models.baseline_svr --config configs/baseline.yaml
python -m agedet.training.train --config configs/resnet50.yaml
python -m agedet.training.train --config configs/resnet50_dex.yaml
python -m agedet.training.train --config configs/efficientnet.yaml

python -m agedet.training.evaluate --config configs/resnet50.yaml
python -m agedet.training.evaluate --config configs/resnet50_dex.yaml
python -m agedet.training.evaluate --config configs/efficientnet.yaml

python -m agedet.utils.comparison
pytest -q
```

Training and evaluation artefacts are written under `experiments/`; figures
used in this report are under `report/figures/` and
`experiments/results/plots/`. The comparison table is generated from the
evaluation JSONs and history CSVs by `src/agedet/utils/comparison.py`.
