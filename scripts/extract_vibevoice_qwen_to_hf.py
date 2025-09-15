import argparse
import os
from transformers import AutoConfig
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vv_model', default='microsoft/VibeVoice-1.5B')
    ap.add_argument('--out_dir', default='models/vibevoice-qwen2-1.5b-hf')
    args = ap.parse_args()

    print(f"Loading VibeVoice model: {args.vv_model}")
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.vv_model, torch_dtype='float32')
    print("Extracting language_model (Qwen2Model)...")
    qwen = model.model.language_model
    os.makedirs(args.out_dir, exist_ok=True)

    # Save config and weights as a plain Qwen2Model
    print(f"Saving Qwen2Model to {args.out_dir}")
    qwen.save_pretrained(args.out_dir)

    # Save the tokenizer aligned with VibeVoice (includes special tokens)
    print("Saving tokenizer aligned with VibeVoice processor")
    processor = VibeVoiceProcessor.from_pretrained(args.vv_model)
    processor.tokenizer.save_pretrained(args.out_dir)
    print("DONE")

if __name__ == '__main__':
    main()

