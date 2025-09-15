#!/usr/bin/env bash
set -euo pipefail

# Quick-run helper for the community VibeVoice fork on Apple M-series (MPS)
# - Clones fork if missing
# - Installs the package into current venv
# - Optionally prefetches weights from Hugging Face
# - Runs the demo inference_from_file.py on MPS

VV_DIR="external/VibeVoice"
MODEL_ID="microsoft/VibeVoice-1.5B"
TXT_PATH="my_script.txt"
SPEAKERS="Alice"
DEVICE="mps"
# MLX LLM swap is deprecated; default off
USE_MLX=0
MLX_PATH="models/qwen2.5-1.5b-mlx4"
PREFETCH=0
# Defaults: fast path on Apple GPU
STEPS=6
MPS_FP16=1
# Auto Core ML decoder path (used if present)
COREML_PATH="models/ac_decoder.mlpackage"
USE_COREML_AUTO=1

usage() {
  cat <<USAGE
Usage: $0 [--prefetch] [--speakers "Alice"] [--text PATH] [--device mps] \
          [--steps N] [--mps-fp16] [--no-coreml] [--coreml-path PATH]

Examples:
  $0 --prefetch --steps 8 --speakers "Alice"
  $0 --text convo.txt --speakers "Andrew Ava"
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefetch) PREFETCH=1; shift ;;
    --speakers) SPEAKERS=${2:?}; shift 2 ;;
    --steps) STEPS=${2:?}; shift 2 ;;
    --text|--txt) TXT_PATH=${2:?}; shift 2 ;;
    --device) DEVICE=${2:?}; shift 2 ;;
    --no-mlx) USE_MLX=0; shift ;;
    --mlx-path) MLX_PATH=${2:?}; shift 2 ;;
    --mps-fp16) MPS_FP16=1; shift ;;
    --no-coreml) USE_COREML_AUTO=0; shift ;;
    --coreml-path) COREML_PATH=${2:?}; USE_COREML_AUTO=1; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

# Ensure we are in a venv and python is available
if ! command -v python >/dev/null 2>&1; then
  if [[ -f .venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
  fi
fi
command -v python >/dev/null 2>&1 || { echo "python not found; activate a venv"; exit 1; }

mkdir -p external
if [[ ! -d "$VV_DIR" ]]; then
  git clone https://github.com/rsxdalv/VibeVoice.git "$VV_DIR"
fi

python -m pip install -U pip setuptools wheel huggingface_hub
python -m pip install -e "$VV_DIR"

if [[ $PREFETCH -eq 1 ]]; then
  huggingface-cli download "$MODEL_ID" --repo-type model || true
fi

# Default single-speaker script if none provided
if [[ ! -f "$TXT_PATH" ]]; then
  cat > "$TXT_PATH" << 'TXT'
Speaker 1: Hey there! This is VibeVoice speaking on my Mac.
It’s generating real speech now, not just a sine beep.
TXT
fi

export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-1.9}

python "$VV_DIR"/demo/inference_from_file.py \
  --device "$DEVICE" \
  --model_path "$MODEL_ID" \
  --txt_path "$TXT_PATH" \
  --speaker_names $SPEAKERS \
  --output_dir out \
  ${STEPS:+--inference_steps $STEPS} \
  $( [ "${MPS_FP16:-0}" = "1" ] && printf -- "--mps_fp16" ) \
  $( [ "${USE_COREML_AUTO:-0}" = "1" ] && [ -e "$COREML_PATH" ] && printf -- "--coreml_decoder %s" "$COREML_PATH" ) \
  $( [ "$USE_MLX" = "1" ] && printf -- "--use_mlx_lm --mlx_lm_path %s" "$MLX_PATH" )

echo "DONE. Check the 'out' folder for generated WAV files."
