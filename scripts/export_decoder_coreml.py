#!/usr/bin/env python
import argparse
import torch
import coremltools as ct
from coremltools.optimize.coreml import linear_quantize_weights

from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='microsoft/VibeVoice-1.5B')
    ap.add_argument('--out', default='models/ac_decoder.mlpackage')
    ap.add_argument('--seq', type=int, default=1, help='latent time steps (T) to trace; 1 is streaming-friendly')
    args = ap.parse_args()

    print('Loading VibeVoice...')
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.float32)
    dec = model.model.acoustic_tokenizer.decoder.cpu().float().eval()

    vae_dim = model.model.acoustic_tokenizer.config.vae_dim
    sample_shape = (1, vae_dim, args.seq)
    example = torch.randn(*sample_shape)
    print(f'Tracing decoder with input shape {sample_shape} ...')
    traced = torch.jit.trace(dec, example)
    print('Converting to Core ML...')
    mlmodel = ct.convert(traced, inputs=[ct.TensorType(shape=sample_shape)])
    print('Quantizing weights to 8-bit...')
    try:
        from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig
        qcfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric"))
        mlmodel = linear_quantize_weights(mlmodel=mlmodel, config=qcfg)
    except Exception as e:
        print(f"Warning: 8-bit quantization failed ({e}); saving unquantized model.")
    out_path = args.out
    if not out_path.endswith('.mlpackage'):
        out_path = out_path.rsplit('.', 1)[0] + '.mlpackage'
    mlmodel.save(out_path)
    print(f'Saved Core ML decoder to {out_path}')

if __name__ == '__main__':
    main()
