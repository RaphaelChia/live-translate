from __future__ import annotations

from app.audio import list_audio_devices


def main() -> None:
    devices = list_audio_devices()
    print("Detected audio devices:")
    for idx, device in enumerate(devices):
        print(
            f"[{idx}] {device.get('name')} | "
            f"in={device.get('max_input_channels')} | "
            f"out={device.get('max_output_channels')} | "
            f"default_sr={device.get('default_samplerate')}"
        )


if __name__ == "__main__":
    main()
