# VibeVoice Mac Inference (MPS FP16 + Core ML)

This repo focuses on fast local inference for VibeVoice on Apple silicon using:
- PyTorch MPS in 16‑bit (FP16) for the diffusion pipeline
- Optional Core ML decoder acceleration for extra speed
- Helper script to bootstrap the community VibeVoice fork and run demos

Note: MLX/4‑bit LLM integration has been deprecated in this repo. The recommended path is MPS FP16 with optional Core ML decoder.

## Quick Local Run (M‑series Macs)
Run the official VibeVoice demo on Apple GPU (MPS) with optional Core ML decoder.

1) Create a venv and install basics
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -U torch torchvision torchaudio coremltools huggingface_hub
```

2) Clone the community fork (official repo was disabled as of Sept 2025)
```bash
git clone https://github.com/rsxdalv/VibeVoice.git
cd VibeVoice
pip install -e .
cd -
```

3) Prefetch model weights from Hugging Face (optional)
```bash
huggingface-cli download microsoft/VibeVoice-1.5B --repo-type model || true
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
python external/VibeVoice/demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path my_script.txt \
  --speaker_names Alice \
  --output_dir out \
  --inference_steps 10
```

Multi‑speaker example
```bash
cat > convo.txt << 'TXT'
Speaker 1: Welcome to our tiny podcast!
Speaker 2: Glad to be here—let’s make some audio.
TXT

python external/VibeVoice/demo/inference_from_file.py \
  --device mps \
  --model_path microsoft/VibeVoice-1.5B \
  --txt_path convo.txt \
  --speaker_names Andrew Ava \
  --output_dir out
```

Tip: names map in order (Speaker 1→Andrew, Speaker 2→Ava).

## Speed Modes (Apple GPU)

- Fast on M‑series (no extra setup):
  - `--inference_steps 6 --mps_fp16` → ~17.3s to generate ~8.0s audio (RTF ≈ 2.2×)
  - `--inference_steps 8 --mps_fp16` → ~19.7s for ~6.5s audio (RTF ≈ 3.0×)
- Faster with Core ML decoder (optional):
  - Export once: `python scripts/export_decoder_coreml.py --out models/ac_decoder.mlpackage --seq 1`
  - Run: add `--coreml_decoder models/ac_decoder.mlpackage`
  - Example: `--inference_steps 6 --mps_fp16 --coreml_decoder models/ac_decoder.mlpackage` → ~14.0s for ~8.1s audio (RTF ≈ 1.7×)
- Baseline reference:
  - `--inference_steps 10` (FP32) → ~165s for ~7.5s audio (RTF ≈ 22×)

Recommended command (one‑liner):
```bash
python external/VibeVoice/demo/inference_from_file.py \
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

## Convenience Script

Use the helper to clone the fork, install it, prefetch weights (optional), and run:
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
- `--no-coreml` disables auto‑use of a local Core ML decoder if present.
- `--coreml-path PATH` overrides decoder path.

## Notes

- MLX support is deprecated in this repo; current guidance is MPS FP16 with optional Core ML decoder.
- Local artifacts and models are ignored by Git (`.venv/`, `models/`, `out/`, etc.). Use Git LFS if you plan to commit large binaries.

