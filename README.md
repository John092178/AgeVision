# AgeVision — Facial Age Estimation (`agedet`)

Facial age estimation on UTKFace with a classical HOG+LBP/SVR baseline and CNN
backbones (ResNet50, EfficientNet-B0) using either direct regression or DEX
(deep expectation over 0–100 age classes) heads. The repository includes data
preparation, face detection/cropping, training with resume support, evaluation
with subgroup breakdowns and Grad-CAM, single-image and webcam inference, a
Streamlit demo, and CPU unit tests.

## Results snapshot

Held-out test split, n = 3,556 (metrics in years; CS = cumulative score):

| Model | MAE | RMSE | CS@5 | CS@10 |
|---|---:|---:|---:|---:|
| HOG+LBP + SVR (128 px) | 7.2438 | 10.0170 | 48.26% | 75.11% |
| ResNet50 regression, epoch 22 (224 px) | 4.7193 | **6.7534** | 64.45% | 88.10% |
| ResNet50-DEX, epoch 23 (224 px) | **4.5758** | 6.8001 | **67.46%** | **88.39%** |

The ResNet50 regression run stopped at epoch 22 because the training session was
interrupted; epoch 22 was the best validation checkpoint. ResNet50-DEX completed
all 25 epochs and its best checkpoint (epoch 23) improves MAE by 0.14 years and
CS@5 by 3.0 percentage points over regression. Full details and limitations are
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
notebooks/      EDA, baseline, and results analysis
```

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
