# Project Rules for OpenCode

## Overview
`age-detection` is a computer vision project for facial age estimation using the UTKFace dataset, supporting both classical baselines (SVR) and deep learning models (ResNet50, EfficientNet) with regression / DEX heads.

## Conventions
- Source code lives under `src/agedet/`.
- Keep configuration in `configs/*.yaml` rather than hardcoding hyperparameters.
- Never commit raw datasets (`data/raw/`) or model checkpoints (`experiments/checkpoints/`).
- Write unit tests under `tests/` and run `pytest` before finalizing changes.
- Log evaluation metrics (MAE, RMSE, CS@5) consistently to `experiments/results/`.
