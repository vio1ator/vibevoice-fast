# VibeVoice Mac Quantized Pipeline (Max-Speed Split)

This project sets up a Mac-optimized pipeline for VibeVoice-like speech generation:
- LLM (Qwen-2.5-1.5B) quantized to 4-bit with MLX
- Diffusion head + σ-VAE decoder in FP16 on PyTorch MPS
- DiSA step annealing + DPM-Solver++ for fewer diffusion steps
- Runnable demo + tiny benchmarks

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -U mlx mlx-lm transformers huggingface_hub safetensors
pip install -U torch torchvision torchaudio coremltools
./scripts/convert_qwen_to_mlx.sh
python run_demo.py
```

## Quick Local Run (M-series Macs)
The following uses a community fork of the VibeVoice repo and the public model card from Hugging Face to run the official demo on Apple GPU (MPS).

1) Create a venv & install basics
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip setuptools wheel
```

2) Grab the community fork (official repo reportedly disabled as of Sept 5, 2025)
```bash
git clone https://github.com/rsxdalv/VibeVoice.git
cd VibeVoice
pip install -e .
```

3) Prefetch model weights from Hugging Face
```bash
pip install -U huggingface_hub
huggingface-cli download microsoft/VibeVoice-1.5B --repo-type model
```

4) Optional: give MPS more headroom
```bash
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.9  # 0.0 removes the cap
```

5) Make a tiny script file (single speaker)
```bash
cat > my_script.txt << 'TXT'
Speaker 1: Hey there! This is VibeVoice speaking on my Mac.
It’s generating real speech now, not just a sine beep.
TXT
```

6) Run inference on Apple GPU (MPS)
```bash
python demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path my_script.txt \
  --speaker_names Alice \
  --output_dir out \
  --inference_steps 10
```

Multi-speaker example
```bash
cat > convo.txt << 'TXT'
Speaker 1: Welcome to our tiny podcast!
Speaker 2: Glad to be here—let’s make some audio.
TXT

python demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path convo.txt \
  --speaker_names Andrew Ava \
  --output_dir out
```

Tip: names map in order, e.g., Speaker 1→Andrew, Speaker 2→Ava.

## Speed Modes (Apple GPU)

- Fast on M‑series without extra setup:
  - `--inference_steps 6 --mps_fp16` → ~17.3s to generate ~8.0s audio (RTF ≈ 2.2×)
  - `--inference_steps 8 --mps_fp16` → ~19.7s for ~6.5s audio (RTF ≈ 3.0×)
- Even faster with Core ML decoder (optional):
  - Export once: `python scripts/export_decoder_coreml.py --out models/ac_decoder.mlpackage --seq 1`
  - Run: add `--coreml_decoder models/ac_decoder.mlpackage`
  - Example: `--inference_steps 6 --mps_fp16 --coreml_decoder models/ac_decoder.mlpackage` → ~14.0s for ~8.1s audio (RTF ≈ 1.7×)
- Baseline reference:
  - `--inference_steps 10` (FP32) → ~165s for ~7.5s audio (RTF ≈ 22×)

Recommended command (one‑liner):
```bash
python demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path my_script.txt \
  --speaker_names Alice \
  --output_dir out \
  --inference_steps 6 \
  --mps_fp16
```

Tuning flags (advanced):
- `--sampler {dpmsolverpp, dpmsolverpp_heun}`: second‑order solvers for better quality at low steps.
- `--karras`: use Karras sigmas (helps few‑step quality).
- `--timestep_spacing {linspace,leading,trailing}`: experiment with step schedules.

## Convenience script

Use the helper to clone the community fork, install it, prefetch weights (optional), and run:
```bash
./scripts/quick_run_vibevoice.sh --prefetch --speakers "Alice" --steps 6 --mps-fp16
# With Core ML decoder (after export):
python scripts/export_decoder_coreml.py --out models/ac_decoder.mlpackage --seq 1
python external/VibeVoice/demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path my_script.txt \
  --speaker_names Alice \
  --output_dir out \
  --inference_steps 6 \
  --mps_fp16 \
  --coreml_decoder models/ac_decoder.mlpackage
```

Flags:
- `--steps N` sets diffusion steps.
- `--mps-fp16` enables half precision on Apple GPU.
- `--no-mlx` runs without the experimental MLX LLM swap.
- `--mlx-path DIR` and `--no-mlx`/default toggle the experimental MLX LLM backend.

## MLX 4‑bit LLM (experimental)

This repo includes an experimental path to swap the language model (Qwen‑2.5‑1.5B) to an MLX 4‑bit backend on Apple silicon. The wiring is in place (`--use_mlx_lm --mlx_lm_path <dir>`), but full end‑to‑end enablement is pending a small generator tweak to avoid large temporary GPU buffers. For now, prefer the MPS FP16 fast mode above for best real‑time performance.
