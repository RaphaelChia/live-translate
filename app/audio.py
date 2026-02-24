from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wav_write


def list_audio_devices() -> list[dict]:
    devices = sd.query_devices()
    return [dict(device) for device in devices]


def get_device_info(device_index: int) -> dict:
    return dict(sd.query_devices(device_index))


def find_input_device_index(preferred_name: str, fallback_name: str | None = None) -> int:
    devices = list_audio_devices()
    preferred_lower = preferred_name.lower()
    fallback_lower = fallback_name.lower() if fallback_name else None

    for idx, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0 and preferred_lower in device.get("name", "").lower():
            return idx

    if fallback_lower:
        for idx, device in enumerate(devices):
            if device.get("max_input_channels", 0) > 0 and fallback_lower in device.get("name", "").lower():
                return idx

    raise RuntimeError(
        f"Could not find input device matching preferred='{preferred_name}' "
        f"or fallback='{fallback_name}'. Run scripts/list_devices.py and update configs/default.json."
    )


def capture_seconds(device_index: int, sample_rate_hz: int, channels: int, seconds: float) -> np.ndarray:
    frame_count = int(math.ceil(sample_rate_hz * seconds))
    try:
        audio = sd.rec(
            frame_count,
            samplerate=sample_rate_hz,
            channels=channels,
            dtype="float32",
            device=device_index,
        )
        sd.wait()
    except Exception as exc:  # sounddevice throws PortAudioError subclasses at runtime
        raise RuntimeError(
            "Audio capture failed. Check device availability, microphone permissions, "
            f"and sample rate compatibility (configured: {sample_rate_hz} Hz)."
        ) from exc
    return audio


def write_wav(path: str | Path, sample_rate_hz: int, audio: np.ndarray) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert to int16 PCM for broad CLI compatibility.
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    wav_write(str(output_path), sample_rate_hz, pcm)


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def rms_per_channel(audio: np.ndarray) -> list[float]:
    if audio.size == 0:
        return []
    if audio.ndim == 1:
        return [rms(audio)]
    return [float(np.sqrt(np.mean(np.square(audio[:, idx])))) for idx in range(audio.shape[1])]


def ensure_device_compatibility(device_index: int, sample_rate_hz: int, channels: int) -> None:
    device = sd.query_devices(device_index)
    max_in = int(device.get("max_input_channels", 0))
    if max_in < channels:
        raise RuntimeError(
            f"Configured channels={channels}, but device '{device.get('name')}' supports only {max_in} input channel(s)."
        )
    default_sr = float(device.get("default_samplerate", 0.0))
    if default_sr and abs(default_sr - float(sample_rate_hz)) > 1.0:
        print(
            "Warning: device default sample rate is "
            f"{default_sr:.0f} Hz, config uses {sample_rate_hz} Hz. "
            "If capture errors occur, align sample rates in Audio MIDI Setup and configs/default.json."
        )
