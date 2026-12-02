# Age Detection (`agedet`)

Facial age estimation pipeline using UTKFace, featuring face detection/alignment, classical baseline (SVR), and CNN backbones (ResNet50, EfficientNet) with regression and DEX heads.

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

## Project Structure

- `configs/`: Experiment configurations (`baseline.yaml`, `resnet50.yaml`, `efficientnet.yaml`)
- `data/`: Raw, processed, and split dataset artifacts
- `src/agedet/`: Core Python package (`data`, `detection`, `models`, `training`, `inference`, `utils`)
- `app/`: Streamlit demo application
- `notebooks/`: EDA, baseline, and results analysis notebooks
- `experiments/`: Checkpoints, logs, and evaluation outputs
- `scripts/`: Helper shell scripts for downloading, training, and evaluation
- `tests/`: Unit tests
- `report/`: Final report and figures
