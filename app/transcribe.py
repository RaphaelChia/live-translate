from __future__ import annotations

import re
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.audio import write_wav


SEGMENT_LINE_RE = re.compile(
    r"^\[(?P<start>\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2}\.\d{3})\]\s*(?P<text>.*)$"
)


@dataclass(frozen=True)
class TranscriptionSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    segments: list[TranscriptionSegment]
    time_origin_seconds: float = 0.0


def _parse_hhmmss_millis(value: str) -> float:
    hours, minutes, seconds_millis = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds_millis)


def _collect_transcription(proc_stdout: str) -> TranscriptionResult:
    text_lines: list[str] = []
    segments: list[TranscriptionSegment] = []
    for line in proc_stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = SEGMENT_LINE_RE.match(stripped)
        if match:
            text = match.group("text").strip()
            if text:
                segment = TranscriptionSegment(
                    start_seconds=_parse_hhmmss_millis(match.group("start")),
                    end_seconds=_parse_hhmmss_millis(match.group("end")),
                    text=text,
                )
                segments.append(segment)
            continue
        if not stripped.startswith("["):
            text_lines.append(stripped)
    text = "\n".join(text_lines).strip()
    if not text and segments:
        text = " ".join(segment.text for segment in segments).strip()
    return TranscriptionResult(text=text, segments=segments)


def _run_whisper_cli(
    *,
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    input_wav: str | Path,
    language: str,
    translate: bool,
    no_timestamps: bool,
    prompt: str | None = None,
) -> TranscriptionResult:
    binary = resolve_whisper_binary(whisper_cpp_dir)
    cmd = [
        str(binary),
        "-m",
        str(Path(model_path)),
        "-f",
        str(Path(input_wav)),
        "-l",
        language,
        "-np",
    ]
    if no_timestamps:
        cmd.append("-nt")
    if translate:
        cmd.append("-tr")
    if prompt:
        cmd.extend(["-p", prompt])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"whisper command failed ({proc.returncode}).\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )
    return _collect_transcription(proc.stdout)


def resolve_whisper_binary(whisper_cpp_dir: str | Path) -> Path:
    root = Path(whisper_cpp_dir)
    candidates = [
        root / "build" / "bin" / "whisper-cli",
        root / "main",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise RuntimeError(
        f"Could not find whisper binary in '{root}'. "
        "Expected build/bin/whisper-cli or main."
    )


def transcribe_wav(
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    input_wav: str | Path,
    language: str = "en",
    translate: bool = False,
) -> str:
    result = _run_whisper_cli(
        whisper_cpp_dir=whisper_cpp_dir,
        model_path=model_path,
        input_wav=input_wav,
        language=language,
        translate=translate,
        no_timestamps=True,
    )
    return result.text


def transcribe_wav_result(
    *,
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    input_wav: str | Path,
    language: str = "en",
    translate: bool = False,
    prompt: str | None = None,
) -> TranscriptionResult:
    return _run_whisper_cli(
        whisper_cpp_dir=whisper_cpp_dir,
        model_path=model_path,
        input_wav=input_wav,
        language=language,
        translate=translate,
        no_timestamps=False,
        prompt=prompt,
    )


class RollingContextTranscriber:
    def __init__(
        self,
        *,
        sample_rate_hz: int,
        whisper_cpp_dir: str | Path,
        model_path: str | Path,
        language: str,
        translate: bool,
        context_window_seconds: float,
        prompt_chars: int,
    ) -> None:
        if context_window_seconds <= 0:
            raise ValueError("context_window_seconds must be > 0")
        self._sample_rate_hz = sample_rate_hz
        self._whisper_cpp_dir = whisper_cpp_dir
        self._model_path = model_path
        self._language = language
        self._translate = translate
        self._context_window_seconds = context_window_seconds
        self._prompt_chars = prompt_chars
        self._chunks: deque[tuple[float, np.ndarray]] = deque()
        self._chunk_frames = 0
        self._max_frames = max(1, int(sample_rate_hz * context_window_seconds))
        self._prompt_tail = ""

    def transcribe(self, *, chunk_start_seconds: float, audio: np.ndarray) -> TranscriptionResult:
        self._chunks.append((chunk_start_seconds, audio))
        self._chunk_frames += int(audio.shape[0])
        while self._chunk_frames > self._max_frames and self._chunks:
            _, old = self._chunks.popleft()
            self._chunk_frames -= int(old.shape[0])

        if not self._chunks:
            return TranscriptionResult(text="", segments=[], time_origin_seconds=chunk_start_seconds)

        window_start_seconds = self._chunks[0][0]
        merged = np.concatenate([chunk for _, chunk in self._chunks], axis=0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            wav_path = Path(temp_file.name)
        try:
            write_wav(wav_path, self._sample_rate_hz, merged)
            result = transcribe_wav_result(
                whisper_cpp_dir=self._whisper_cpp_dir,
                model_path=self._model_path,
                input_wav=wav_path,
                language=self._language,
                translate=self._translate,
                prompt=self._prompt_tail or None,
            )
        finally:
            wav_path.unlink(missing_ok=True)

        if result.text:
            self._prompt_tail = result.text[-self._prompt_chars :]
        return TranscriptionResult(
            text=result.text,
            segments=result.segments,
            time_origin_seconds=window_start_seconds,
        )
