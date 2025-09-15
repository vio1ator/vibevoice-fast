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

