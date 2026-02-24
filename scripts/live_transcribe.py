from __future__ import annotations

import argparse

from app.audio import ensure_device_compatibility, find_input_device_index, get_device_info
from app.config import load_config
from app.streaming import live_transcribe_loop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run near-real-time transcription loop.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Optional iteration limit for quick verification runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    audio_cfg = config["audio"]
    path_cfg = config["paths"]
    tx_cfg = config["transcription"]
    runtime_cfg = config.get("runtime", {})
    stitching_cfg = runtime_cfg.get("stitching", {})
    backend_cfg = runtime_cfg.get("transcription_backend", {})

    device_index = find_input_device_index(
        preferred_name=audio_cfg["preferred_input_device"],
        fallback_name=audio_cfg["fallback_input_device"],
    )
    ensure_device_compatibility(
        device_index=device_index,
        sample_rate_hz=audio_cfg["sample_rate_hz"],
        channels=audio_cfg["channels"],
    )
    device_info = get_device_info(device_index)

    print(
        "Starting live transcription.\n"
        f"device_index={device_index}, device_name={device_info.get('name')}, "
        f"input_channels={device_info.get('max_input_channels')}, sample_rate={audio_cfg['sample_rate_hz']}, "
        f"chunk={audio_cfg['chunk_seconds']}s, overlap={audio_cfg['overlap_seconds']}s, "
        f"model={path_cfg['whisper_model']}"
    )
    try:
        live_transcribe_loop(
            device_index=device_index,
            sample_rate_hz=audio_cfg["sample_rate_hz"],
            channels=audio_cfg["channels"],
            chunk_seconds=audio_cfg["chunk_seconds"],
            overlap_seconds=audio_cfg["overlap_seconds"],
            silence_rms_threshold=audio_cfg["silence_rms_threshold"],
            whisper_cpp_dir=path_cfg["whisper_cpp_dir"],
            model_path=path_cfg["whisper_model"],
            language=tx_cfg["language"],
            translate=tx_cfg["translate"],
            max_iterations=args.max_iterations,
            capture_block_ms=int(runtime_cfg.get("capture_block_ms", 30)),
            max_queue_chunks=int(runtime_cfg.get("max_queue_chunks", 6)),
            drop_policy=str(runtime_cfg.get("drop_policy", "drop_oldest")),
            inference_workers=int(runtime_cfg.get("inference_workers", 1)),
            stitching_enabled=bool(stitching_cfg.get("enabled", True)),
            stitching_commit_lag_chunks=int(stitching_cfg.get("commit_lag_chunks", 1)),
            stitching_overlap_guard_ms=int(stitching_cfg.get("overlap_guard_ms", 250)),
            stitching_fuzzy_match_threshold=float(stitching_cfg.get("fuzzy_match_threshold", 0.65)),
            stitching_flush_on_silence_ms=int(stitching_cfg.get("flush_on_silence_ms", 900)),
            transcription_backend=str(backend_cfg.get("mode", "chunk_cli")),
            context_window_seconds=float(backend_cfg.get("context_window_seconds", 20.0)),
            context_prompt_chars=int(backend_cfg.get("context_prompt_chars", 200)),
        )
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except RuntimeError as exc:
        print(f"Runtime error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
