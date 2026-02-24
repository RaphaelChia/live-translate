from __future__ import annotations

import argparse

from app.config import load_config
from app.transcribe import transcribe_wav


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe a WAV file with whisper.cpp.")
    parser.add_argument("--wav", required=True, help="Path to WAV file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    path_cfg = config["paths"]
    tx_cfg = config["transcription"]

    text = transcribe_wav(
        whisper_cpp_dir=path_cfg["whisper_cpp_dir"],
        model_path=path_cfg["whisper_model"],
        input_wav=args.wav,
        language=tx_cfg["language"],
        translate=tx_cfg["translate"],
    )
    print(text if text else "(empty transcription)")


if __name__ == "__main__":
    main()
