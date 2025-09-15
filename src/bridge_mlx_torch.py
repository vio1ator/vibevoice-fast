import numpy as np
import mlx.core as mx
import torch


def mlx_to_torch_fp16(arr: mx.array, device: str = "mps"):
    """Zero-copy NumPy view of an MLX array, then move to Torch FP16 on MPS."""
    np_view = np.array(arr, copy=False)
    return torch.from_numpy(np_view).to(device, dtype=torch.float16)

