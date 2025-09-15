# codex_todo.md

> **Execution policy (for the agent):** Work only inside the current folder. Prefer `pip` + Python venv. Do **not** use `sudo`. Use Apple Metal (MPS/MLX) where applicable. After each step, commit changes to Git.

## Goal
Set up a fast, Mac‑optimized pipeline for **VibeVoice “max‑speed split”**:
- Quantize the **Qwen‑2.5‑1.5B** backbone to **4‑bit** using **MLX**.
- Keep the diffusion head + σ‑VAE decoder in **FP16** (PyTorch MPS).
- Add **DiSA** step‑annealing with **DPM‑Solver++** to reduce diffusion steps.
- Provide a runnable demo + basic benchmarks on Apple silicon.

---

## Step 0 — Initialize repo & environment
1. Initialize a Git repo and Python virtual environment (3.10–3.12).
2. Install runtime dependencies (MLX/MLX‑LM, PyTorch on MPS, tooling).

**Run (shell):**
```bash
git init

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel

# Core deps
pip install -U mlx mlx-lm transformers huggingface_hub safetensors

# PyTorch (uses MPS automatically on Apple silicon)
pip install -U torch torchvision torchaudio

# Optional: Core ML tooling for later export experiments
pip install -U coremltools

# Helpful lib for demo audio (installed lazily in the script if missing)
# pip install scipy

git add -A && git commit -m "chore: repo init + deps"
```

**Write:** `README.md` (overwrite if exists) with the following contents:
```markdown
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
```

---

## Step 1 — Convert & quantize the LLM with MLX
1. Create `models/` and `scripts/` directories.
2. Add a conversion script that produces **4‑bit** MLX weights for **Qwen/Qwen2.5-1.5B**.

**Run (shell):**
```bash
mkdir -p models scripts src results
```

**Write:** `scripts/convert_qwen_to_mlx.sh` (make executable) with:
```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p models
python -m mlx_lm.convert   --hf-path Qwen/Qwen2.5-1.5B   --mlx-path ./models/qwen2.5-1.5b-mlx4   --trust-remote-code   --eos-token "<|endoftext|>"   -q
echo "DONE: MLX 4-bit model at models/qwen2.5-1.5b-mlx4"
```

**Run (shell):**
```bash
chmod +x scripts/convert_qwen_to_mlx.sh
./scripts/convert_qwen_to_mlx.sh
git add -A && git commit -m "feat: MLX 4-bit conversion for Qwen2.5-1.5B"
```

> If model download from Hugging Face requires auth, set `export HUGGINGFACE_HUB_TOKEN=<your_token>` and rerun.

---

## Step 2 — Bridge MLX ↔ PyTorch (MPS)
Create a helper to convert MLX arrays to Torch tensors on the MPS device (FP16).

**Write:** `src/bridge_mlx_torch.py`
```python
import numpy as np
import mlx.core as mx
import torch

def mlx_to_torch_fp16(arr: mx.array, device: str = "mps"):
    """Zero-copy NumPy view of an MLX array, then move to Torch FP16 on MPS."""
    np_view = np.array(arr, copy=False)
    return torch.from_numpy(np_view).to(device, dtype=torch.float16)
```

**Run (shell):**
```bash
git add -A && git commit -m "feat: MLX→Torch FP16 bridge helper"
```

---

## Step 3 — Add DiSA + DPM-Solver++ sampler utilities
Provide a tiny DiSA schedule utility to reduce diffusion steps as generation progresses.

**Write:** `src/sampling.py`
```python
def disa_steps(i: int, N: int, hi: int = 18, lo: int = 6) -> int:
    """
    Diffusion Step Annealing (DiSA):
    Return number of denoise steps for the i-th frame out of N total,
    linearly annealing from hi to lo.
    """
    if N <= 1:
        return hi
    return int(hi - (hi - lo) * (i / (N - 1)))
```

**Run (shell):**
```bash
git add -A && git commit -m "feat: DiSA schedule utility"
```

> Integrate DPM-Solver++ from your diffusion stack when wiring real models.

---

## Step 4 — Demo runner (works even without official model code)
Create a runnable demo that:
- Simulates LLM compute to report token/s throughput (MLX).
- Writes a short WAV tone so the pipeline produces an artifact.
- Prints a small JSON benchmark summary.

**Write:** `run_demo.py`
```python
import time, json, numpy as np
import mlx.core as mx

def bench_llm_tokens(num_tokens=256, hidden=4096):
    t0 = time.time()
    x = mx.random.uniform(shape=(num_tokens, hidden))
    mx.eval(x)  # force compute
    dt = time.time() - t0
    return {"tokens": num_tokens, "tok_s": round(num_tokens / max(dt, 1e-6), 2), "hidden": hidden}

def write_wav_stub(seconds=2, sr=16000, freq=440.0, path="out.wav"):
    try:
        from scipy.io.wavfile import write
    except Exception:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy"])
        from scipy.io.wavfile import write
    t = np.linspace(0, seconds, int(sr*seconds), endpoint=False)
    wave = 0.2*np.sin(2*np.pi*freq*t)
    write(path, sr, (wave*32767).astype(np.int16))
    return path

if __name__ == "__main__":
    stats = bench_llm_tokens()
    wav = write_wav_stub()
    print(json.dumps({"bench": stats, "wav": wav}, indent=2))
```

**Run (shell):**
```bash
python run_demo.py
git add -A && git commit -m "feat: demo + tiny bench and WAV stub"
```

**Accept if:**
- The script prints a JSON object including `tok_s`.
- A file `out.wav` is created in the repo root.

---

## Step 5 — Makefile & convenience scripts
Add a simple Makefile to standardize common actions.

**Write:** `Makefile`
```make
.PHONY: setup convert run_demo clean

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip wheel && 	pip install -U mlx mlx-lm transformers huggingface_hub safetensors && 	pip install -U torch torchvision torchaudio coremltools scipy

convert:
	./scripts/convert_qwen_to_mlx.sh

run_demo:
	python run_demo.py

clean:
	rm -rf models __pycache__ out.wav .venv
```

**Run (shell):**
```bash
git add -A && git commit -m "chore: Makefile for setup/convert/run"
```

---

## Step 6 — (Optional) Export audio blocks to Core ML
When real diffusion/decoder modules are wired in, export them to Core ML with weight-only W8 quantization.

**Write:** `scripts/export_coreml.py`
```python
import torch
import coremltools as ct

def export_to_coreml(module: torch.nn.Module, sample_shape, out_path: str):
    module = module.cpu().float().eval()
    example = torch.randn(*sample_shape)
    traced = torch.jit.trace(module, example)
    mlmodel = ct.convert(traced, inputs=[ct.TensorType(shape=sample_shape)])
    mlmodel = ct.optimize.coreml.linear_quantize_weights(mlmodel)  # W8
    mlmodel.save(out_path)
    print(f"Saved: {out_path}")
```

**Run (shell):**
```bash
git add -A && git commit -m "feat: Core ML export helper (W8)"
```

---

## Step 7 — Results & repo state
Record basic system info and show the repo tree (portable approach; avoid `tree` dependency).

**Run (shell):**
```bash
python - <<'PY'
import platform, json, os, subprocess
info = dict(
    platform=platform.platform(),
    python=platform.python_version(),
)
try:
    chip = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"]).decode().strip()
    info["chip"] = chip
except Exception:
    pass
os.makedirs("results", exist_ok=True)
open("results/report.md","w").write("# Results\n\n````json\n"+json.dumps(info, indent=2)+"\n````\n")
PY

# portable repo listing
python - <<'PY'
import os
for root, _, files in os.walk("."):
    for f in files:
        p=os.path.join(root,f)
        if ".git" not in p:
            print(p)
PY

git add -A && git commit -m "docs: results report + repo listing"
```

---

## Acceptance criteria
- MLX 4‑bit model exists at `models/qwen2.5-1.5b-mlx4` (directory with quantized shards).
- `python run_demo.py` prints a JSON bench and writes `out.wav`.
- Project contains `scripts/convert_qwen_to_mlx.sh`, `src/bridge_mlx_torch.py`, `src/sampling.py`, `scripts/export_coreml.py`, `Makefile`, and `results/report.md`.
- All steps are committed in Git without untracked changes.

## Notes
- When wiring the **real diffusion head and σ‑VAE decoder**, keep them **FP16 on MPS** initially. If you need further speed, try Core ML export with **W8** (and cautiously **W8A8**), keeping layer norms/time embeddings in FP16 if artifacts appear.
- For very long generations, consider KV‑cache compression (INT8/FP8) in your attention implementation; this doc does not change your LLM code path, but your runtime can adopt a per‑head quantized KV cache if desired.
- If Hugging Face throttles downloads, retry or set `HF_HUB_ENABLE_HF_TRANSFER=1` for faster transfer where supported.
