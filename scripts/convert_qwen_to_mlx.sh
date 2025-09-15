#!/usr/bin/env bash
set -euo pipefail
mkdir -p models

# Use the MLX-LM CLI to convert and 4-bit quantize Qwen2.5-1.5B.
# Works best inside the project venv; if not active, we try to find the local one.
if [[ -x ".venv/bin/mlx_lm.convert" ]]; then
  CMD=".venv/bin/mlx_lm.convert"
else
  CMD="mlx_lm.convert"
fi

$CMD \
  --hf-path Qwen/Qwen2.5-1.5B \
  --mlx-path ./models/qwen2.5-1.5b-mlx4 \
  --trust-remote-code \
  -q

echo "DONE: MLX 4-bit model at models/qwen2.5-1.5b-mlx4"
