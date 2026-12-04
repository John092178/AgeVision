# AgeVision — Facial Age Estimation (`agedet`)

Facial age estimation on UTKFace with a classical HOG+LBP/SVR baseline and CNN
backbones (ResNet50, EfficientNet-B0) using either direct regression or DEX
(deep expectation over 0–100 age classes) heads. The repository includes data
preparation, face detection/cropping, training with resume support, evaluation
with subgroup breakdowns and Grad-CAM, single-image and webcam inference, a
Streamlit demo, and CPU unit tests.

## Results snapshot

Held-out test split, n = 3,556. Metrics are in years; CS = cumulative score.
All results come from a **single seed**, so small differences may be noise.
Run 1 (ResNet50 regression) stopped at epoch 22 after an interrupted session.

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

### Subgroup MAE

| Model | 0–10 | 11–20 | 21–30 | 31–40 | 41–50 | 51–60 | 60+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG+LBP + SVR | 6.64 | 7.81 | 4.62 | 5.83 | 7.96 | 10.13 | 15.45 |
| ResNet50 regression | 1.85 | 4.50 | 3.62 | 5.10 | 6.55 | 6.44 | 8.40 |
| ResNet50-DEX | **1.63** | **4.09** | **2.92** | 5.29 | 7.28 | 6.84 | 8.47 |
| EfficientNet-B0-DEX | 1.84 | 5.02 | 3.09 | **5.25** | **6.99** | **6.71** | **7.84** |

| Model | Male | Female | White | Black | Asian | Indian | Others |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG+LBP + SVR | 7.39 | 7.08 | 8.27 | 6.99 | 5.77 | 6.71 | 5.82 |
| ResNet50 regression | 5.03 | 4.37 | 5.03 | 5.36 | 3.60 | 4.53 | 3.58 |
| ResNet50-DEX | **4.87** | **4.25** | **4.93** | **5.22** | 3.42 | 4.35 | 3.31 |
| EfficientNet-B0-DEX | 4.93 | 4.27 | 5.10 | 5.14 | **3.26** | **4.29** | 3.57 |

Key observations:

- **ResNet50 regression → DEX (same backbone):** DEX lowers MAE by 0.14 years
  and raises CS@5 by 3.0 percentage points, mainly on ages below 30. RMSE is
  essentially unchanged (6.8001 vs 6.7534), so DEX helps near-correct
  predictions more than large outliers.
- **ResNet50-DEX → EfficientNet-B0-DEX (same DEX head and schedule):**
  EfficientNet is 5.5× smaller and 32% faster per epoch, with slightly higher
  MAE (4.6153 vs 4.5758), slightly lower RMSE (6.7577 vs 6.8001), and lower
  CS@5/CS@10. The overall difference is small enough that it may be noise; the
  efficiency gain is the clearer result.
- **Age pattern:** the three CNNs are most accurate at 0–10 (1.63–1.85) and
  degrade with age; the baseline is best at 21–30 (4.62) and much worse at
  0–10 (6.64). All four models share a **60+ weakness** (MAE 7.84–15.45), and
  EfficientNet is the best of the CNNs there (7.84).
- **Gender and race:** every model has lower MAE for female than male faces and
  lower MAE for Asian/Others than White/Black faces. These are descriptive
  subgroup gaps, not causal findings; possible explanations (age composition,
  sample size, image quality, annotation bias) are hypotheses only.

The full machine-readable table is
`experiments/results/model_comparison.csv`; the rendered table is
`report/figures/model_comparison_table.png`, and the CNN age-group chart is
`report/figures/mae_by_age_group_cnn.png`. Full discussion and limitations are
in [`report/report.md`](report/report.md).

## Setup

Python 3.10+ is required. From the repository root:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

`torch` with CUDA is optional; training automatically uses CUDA when available
and falls back to CPU. The reference runs used an NVIDIA RTX 2050 (4 GB) with
AMP enabled.

## Data preparation

UTKFace is not redistributed with this repository. Download and prepare it with:

```bash
bash scripts/download_data.sh
python -m agedet.data.parse_utkface --config configs/data.yaml
python -m agedet.data.preprocess --config configs/data.yaml
python -m agedet.data.splits --config configs/data.yaml
```

The processed manifest contains 23,705 usable images: 23,697 detected faces
(23,483 MediaPipe, 214 YuNet/OpenCV DNN) and 8 fallback resizes. Splits are
stratified by age bin at 70/15/15: 16,593 train / 3,556 validation / 3,556 test.

Artefacts are written to `data/processed/` and `data/splits/`; raw data,
processed images, checkpoints, and logs are git-ignored.

## Training

All experiments use two phases: a frozen-backbone head warm-up followed by
end-to-end fine-tuning, AdamW, cosine LR decay, AMP on CUDA, and early stopping
on validation MAE (patience 6). Default schedule: 25 epochs, 5 frozen,
batch size 32, LR 3e-4 → 1e-4.

```bash
# ResNet50 direct regression (run 1)
python -m agedet.training.train --config configs/resnet50.yaml

# ResNet50 DEX
python -m agedet.training.train --config configs/resnet50_dex.yaml

# EfficientNet-B0 DEX (same LR schedule as ResNet50)
python -m agedet.training.train --config configs/efficientnet.yaml
```

Each epoch writes `<experiment>_last.pt` (model, optimizer, scheduler, AMP
scaler, early-stopping and checkpoint state) plus a best checkpoint and CSV
history. Resume an interrupted run with:

```bash
python -m agedet.training.train --config configs/resnet50_dex.yaml --resume
# or an explicit checkpoint
python -m agedet.training.train --config configs/resnet50_dex.yaml --resume path/to/last.pt
```

On resume the CSV history is appended rather than truncated. If the run crosses
the frozen → fine-tune boundary, optimizer/scheduler state is intentionally
reset because the frozen optimizer only tracked the head parameters. With 4 GB
of VRAM, reduce `training.batch_size` in the YAML if you hit OOM.

## Evaluation

```bash
python -m agedet.training.evaluate --config configs/resnet50.yaml
```

The evaluator loads the experiment's best checkpoint, reports MAE, RMSE, CS@5,
CS@10 and subgroup metrics (age group, gender, race), and writes:

- `experiments/results/<experiment>_eval.json`
- `experiments/results/<experiment>_test_predictions.csv`
- `experiments/results/plots/<experiment>/` — predicted-vs-true,
  error histogram, MAE by age group, Grad-CAM samples
- `report/figures/failure_cases_<experiment>.png` — top-20 largest test errors
  with true vs predicted age

Use `--checkpoint`, `--split val`, `--max-samples`, or `--suffix` for variants.

## Inference

Single image (draws boxes/labels when `--output` is given):

```bash
python -m agedet.inference.predict_image \
  --image path/to/face.jpg \
  --config configs/resnet50.yaml \
  --output annotated.jpg
```

The model config selects the architecture and default best checkpoint; override
with `--checkpoint`. Use `--device cpu`, `--no-face-detection`, or `--json` as
needed. Webcam demo (press `q` or Esc to quit):

```bash
python -m agedet.inference.webcam --config configs/resnet50.yaml --camera 0
```

## Streamlit app

```bash
streamlit run app/streamlit_app.py
```

On Windows, double-click `run_app.bat` in the project root for a one-click
launch, or run `run_app.bat cpu` for CPU-only mode. The launcher uses the
project virtual environment, starts the app at http://localhost:8501, and keeps
the terminal open if startup fails.

The sidebar selects the architecture/config, checkpoint, and device. You can
upload an image or browse held-out test examples; the app shows the annotated
face, predicted age, confidence, and per-face details. For a CPU-only demo set
`CUDA_VISIBLE_DEVICES=""` before launching. Screenshots are in
`report/figures/app_streamlit_*.png`.

## Tests

```bash
pytest -q
```

The suite is CPU-only and covers metrics and subgroup aggregation, dataset
loading and transforms, age-bin assignment, face-detector helpers, loss
functions, CNN heads and age conversion, training callbacks/resume state, and
inference drawing/cropping utilities.

## Project structure

```
configs/        data, baseline, ResNet50, ResNet50-DEX, EfficientNet configs
data/           raw/processed/splits (git-ignored)
src/agedet/     data, detection, models, training, inference, utils
app/            Streamlit demo
scripts/        download/train/eval shell helpers
tests/          CPU unit tests
experiments/    checkpoints, logs, results (git-ignored except results)
report/         final report and figures
docs/           generated project overview and file reference PDFs
notebooks/      EDA, baseline, and results analysis
```

## Documentation

Two generated PDFs live in [`docs/`](docs/):

- [`docs/AgeVision_Project_Overview.pdf`](docs/AgeVision_Project_Overview.pdf) — end-to-end project documentation: dataset, preprocessing, models, training, evaluation, verified results, demo, reproducibility, and limitations.
- [`docs/AgeVision_File_Reference.pdf`](docs/AgeVision_File_Reference.pdf) — a map of every folder and tracked file, plus generated/ignored directories and a "which file should I edit?" guide.

Both are built from the verified repository artefacts and figures.

## Notes and limitations

- Face chips come from the preprocessing crop; inference re-applies a 20%
  margin, so crops are expanded twice relative to the original face box.
- DEX targets are clamped to classes 0–100. The test split has no ages above
  100, but 19 train and 2 validation images do.
- The classical baseline used 128 px inputs, while CNNs use 224 px, so the
  baseline/CNN comparison is not resolution-matched.
- Results use a single stratified split rather than k-fold cross-validation;
  subgroup and failure-case analyses are descriptive.
- See [`report/report.md`](report/report.md) for the full discussion.
