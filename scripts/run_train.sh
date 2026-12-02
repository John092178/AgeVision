#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/resnet50.yaml}"
python -m agedet.training.train --config "$CONFIG_PATH"
