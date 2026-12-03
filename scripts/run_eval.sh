#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/resnet50.yaml}"
shift || true
python -m agedet.training.evaluate --config "$CONFIG_PATH" "$@"
