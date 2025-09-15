.PHONY: setup convert run_demo clean

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip wheel && \
	pip install -U mlx mlx-lm transformers huggingface_hub safetensors && \
	pip install -U torch torchvision torchaudio coremltools scipy

convert:
	./scripts/convert_qwen_to_mlx.sh

run_demo:
	python run_demo.py

clean:
	rm -rf models __pycache__ out.wav .venv

