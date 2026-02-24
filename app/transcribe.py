from __future__ import annotations

import subprocess
from pathlib import Path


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
    binary = resolve_whisper_binary(whisper_cpp_dir)
    cmd = [
        str(binary),
        "-m",
        str(Path(model_path)),
        "-f",
        str(Path(input_wav)),
        "-l",
        language,
        "-nt",
        "-np",
    ]
    if translate:
        cmd.append("-tr")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"whisper command failed ({proc.returncode}).\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )

    text_lines: list[str] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("["):
            text_lines.append(stripped)
    return "\n".join(text_lines).strip()
