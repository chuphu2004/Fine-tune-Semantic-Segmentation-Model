#!/usr/bin/env bash
# Chạy từ root repo: bash scripts/prepare_data.sh --destination /content/data <zip...>
set -euo pipefail
python3 -m scripts.prepare_data "$@"
