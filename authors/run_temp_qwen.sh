#!/usr/bin/env zsh
set -euo pipefail

cd "$(dirname "$0")"
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" run_mas.py \
  --config config.yaml \
  --task_id temp_merge_sort_001 \
  --model_key qwen
