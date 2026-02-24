from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from app.config import PROJECT_ROOT, load_config
from app.transcribe import transcribe_wav


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark whisper model latency on one WAV input.")
    parser.add_argument(
        "--wav",
        default="vendor/whisper.cpp/samples/jfk.wav",
        help="Path to WAV test input.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["models/ggml-medium.bin", "models/ggml-large-v3.bin"],
        help="Model paths to benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Number of timed runs per model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    tx_cfg = config["transcription"]
    whisper_cpp_dir = config["paths"]["whisper_cpp_dir"]
    wav_path = str((PROJECT_ROOT / args.wav).resolve())

    print(f"Benchmark input: {wav_path}")
    for model in args.models:
        model_path = (PROJECT_ROOT / model).resolve()
        if not model_path.exists():
            print(f"- {model}: missing, skipped")
            continue

        latencies: list[float] = []
        text_preview = ""
        for _ in range(args.repeats):
            start = time.perf_counter()
            text = transcribe_wav(
                whisper_cpp_dir=whisper_cpp_dir,
                model_path=model_path,
                input_wav=wav_path,
                language=tx_cfg["language"],
                translate=tx_cfg["translate"],
            )
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)
            if text and not text_preview:
                text_preview = text

        median_latency = statistics.median(latencies) if latencies else 0.0
        print(f"- {model}: median={median_latency:.2f}s runs={','.join(f'{v:.2f}' for v in latencies)}")
        if text_preview:
            preview = text_preview[:100].replace("\n", " ")
            print(f"  preview: {preview}")


if __name__ == "__main__":
    main()
