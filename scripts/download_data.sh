#!/usr/bin/env bash
set -euo pipefail

python -m agedet.data.download "$@"
