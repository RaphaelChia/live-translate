from __future__ import annotations

from app.audio import capture_seconds, find_input_device_index, write_wav
from app.config import load_config


def main() -> None:
    config = load_config()
    audio_cfg = config["audio"]
    path_cfg = config["paths"]

    device_index = find_input_device_index(
        preferred_name=audio_cfg["preferred_input_device"],
        fallback_name=audio_cfg["fallback_input_device"],
    )

    print(f"Recording from device index {device_index} for {audio_cfg['capture_test_seconds']} seconds...")
    recording = capture_seconds(
        device_index=device_index,
        sample_rate_hz=audio_cfg["sample_rate_hz"],
        channels=audio_cfg["channels"],
        seconds=audio_cfg["capture_test_seconds"],
    )
    write_wav(
        path=path_cfg["capture_test_wav"],
        sample_rate_hz=audio_cfg["sample_rate_hz"],
        audio=recording,
    )
    print(f"Capture complete: {path_cfg['capture_test_wav']}")


if __name__ == "__main__":
    main()
