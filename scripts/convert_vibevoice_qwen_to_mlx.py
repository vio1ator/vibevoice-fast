#!/usr/bin/env python
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2Model

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen2 as mlx_qwen2
from mlx_lm.utils import save_config, tree_flatten

def save_model_sharded(save_dir: Path, model: nn.Module, max_shard_gb: float = 1.0):
    """Save MLX model weights into multiple shards to avoid large Metal buffers."""
    from mlx.core import save_safetensors
    # Flatten parameters into a dict of name->array
    params = tree_flatten(dict(model.parameters()))
    shard = {}
    shard_bytes = 0
    shard_idx = 1
    max_bytes = int(max_shard_gb * (1024**3))
    for name, arr in params:
        arr_bytes = int(arr.size * arr.itemsize)
        if shard and shard_bytes + arr_bytes > max_bytes:
            out = save_dir / f"model-{shard_idx:05d}-of-xxxx.safetensors"
            save_safetensors(str(out), shard, metadata={"format": "mlx"})
            shard_idx += 1
            shard = {}
            shard_bytes = 0
        shard[name] = arr
        shard_bytes += arr_bytes
    if shard:
        out = save_dir / f"model-{shard_idx:05d}-of-xxxx.safetensors"
        save_safetensors(str(out), shard, metadata={"format": "mlx"})


def load_hf_qwen_weights(hf_dir: Path):
    model = Qwen2Model.from_pretrained(str(hf_dir), torch_dtype=torch.float32)
    sd = model.state_dict()
    # Rename to match MLX parameter keys: add 'model.' prefix
    renamed = {}
    for k, v in sd.items():
        if k.startswith("model."):
            new_k = k
        else:
            new_k = f"model.{k}"
        renamed[new_k] = v.detach().cpu().numpy()
    return renamed


def build_mlx_model_from_config(cfg: Qwen2Config):
    args = mlx_qwen2.ModelArgs(
        model_type="qwen2",
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        vocab_size=cfg.vocab_size,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=getattr(cfg, "max_position_embeddings", 131072),
        rope_theta=getattr(cfg, "rope_theta", 1_000_000.0),
        rope_traditional=False,
        rope_scaling=getattr(cfg, "rope_scaling", None),
        tie_word_embeddings=getattr(cfg, "tie_word_embeddings", True),
    )
    return mlx_qwen2.Model(args)


def main():
    ap = argparse.ArgumentParser(description="Convert VibeVoice Qwen2 HF weights to MLX and optionally quantize to 4-bit.")
    ap.add_argument("--hf_dir", default="models/vibevoice-qwen2-1.5b-hf")
    ap.add_argument("--out_dir", default="models/vibevoice-qwen2-1.5b-mlx4")
    ap.add_argument("--quantize", action="store_true", help="Quantize to 4-bit mxfp4")
    args = ap.parse_args()

    hf_dir = Path(args.hf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading HF config from {hf_dir}")
    cfg = Qwen2Config.from_pretrained(str(hf_dir))
    print("Building MLX model skeleton")
    model = build_mlx_model_from_config(cfg)

    print("Loading HF weights and renaming keys")
    weights = load_hf_qwen_weights(hf_dir)

    print("Loading weights into MLX model (non-strict to allow minor diffs)")
    # Convert numpy -> mx arrays
    mx_weights = {k: mx.array(v) for k, v in weights.items()}
    # MLX expects list of (key, value)
    model.load_weights(list(mx_weights.items()), strict=False)

    if args.quantize:
        print("Quantizing to 4-bit (mxfp4, group_size=32)")
        nn.quantize(model, group_size=32, bits=4, mode="mxfp4")

    config = {
        "model_type": "qwen2",
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "rms_norm_eps": cfg.rms_norm_eps,
        "vocab_size": cfg.vocab_size,
        "num_key_value_heads": cfg.num_key_value_heads,
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", 131072),
        "rope_theta": getattr(cfg, "rope_theta", 1_000_000.0),
        "rope_traditional": False,
        "rope_scaling": getattr(cfg, "rope_scaling", None),
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", True),
    }
    if args.quantize:
        config["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}

    print(f"Saving MLX model to {out_dir} (sharded)")
    save_model_sharded(out_dir, model, max_shard_gb=1.0)
    save_config(config, out_dir)
    print("DONE")


if __name__ == "__main__":
    main()
