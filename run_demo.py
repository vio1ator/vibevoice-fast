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
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wave = 0.2 * np.sin(2 * np.pi * freq * t)
    write(path, sr, (wave * 32767).astype(np.int16))
    return path


if __name__ == "__main__":
    stats = bench_llm_tokens()
    wav = write_wav_stub()
    print(json.dumps({"bench": stats, "wav": wav}, indent=2))

