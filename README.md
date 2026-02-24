# Live Translate

Near-real-time audio transcription and translation pipeline built on `whisper.cpp`.

## What this project does

- Captures audio from a selected input device.
- Splits incoming audio into overlapping chunks.
- Runs chunk transcription with `whisper.cpp`.
- Stitches overlapping chunk results to reduce repeated boundary phrases.
- Optionally translates output text (configured in `configs/default.json`).

## Project structure

- `app/`: core audio capture, streaming, config loading, and transcription wrappers
- `scripts/`: runnable entrypoints for device listing, capture tests, file transcription, live loop, and benchmarks
- `configs/default.json`: runtime settings (audio device, chunking, paths, language, translation)
- `vendor/whisper.cpp`: Whisper runtime source and binaries

## Requirements

- macOS/Linux
- Python 3.11+
- C/C++ toolchain and CMake (to build `whisper.cpp`)

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Build `whisper.cpp`:

```bash
cd vendor/whisper.cpp
cmake -B build
cmake --build build -j
cd ../..
```

4. Download a Whisper model into `models/` (for example `ggml-medium.bin`) and confirm `configs/default.json` paths:

- `paths.whisper_cpp_dir` -> `vendor/whisper.cpp`
- `paths.whisper_model` -> `models/ggml-medium.bin`

## Usage

List available audio devices:

```bash
python -m scripts.list_devices
```

Record a short test capture:

```bash
python -m scripts.capture_test
```

Transcribe a WAV file:

```bash
python -m scripts.transcribe_file --wav tmp/capture_test.wav
```

Start live transcription loop:

```bash
python -m scripts.live_transcribe
```

Quick smoke test with limited iterations:

```bash
python -m scripts.live_transcribe --max-iterations 3
```

Benchmark model latency:

```bash
python -m scripts.benchmark_models
```

Evaluate cross-chunk boundary duplication from saved logs:

```bash
python -m scripts.eval_boundary_stability --baseline tmp/baseline.log --candidate tmp/stable.log
```

## Configuration

Edit `configs/default.json` for:

- input device selection (`audio.preferred_input_device`, `audio.fallback_input_device`)
- sample rate / channels / chunk overlap
- language and translation toggle (`transcription.language`, `transcription.translate`)
- queue and worker tuning under `runtime`
- boundary stitching under `runtime.stitching`
- backend mode under `runtime.transcription_backend`

### Stability-first runtime options

- `runtime.stitching.enabled`: enables overlap-aware dedupe and delayed commit.
- `runtime.stitching.commit_lag_chunks`: number of chunks to wait before emitting text.
- `runtime.stitching.overlap_guard_ms`: ignore segment endings too close to already committed boundaries.
- `runtime.stitching.fuzzy_match_threshold`: overlap confidence threshold before trimming repeated prefix text.
- `runtime.stitching.flush_on_silence_ms`: force-commit pending text after this much continuous silence.
- `runtime.transcription_backend.mode`:
  - `chunk_cli`: per-chunk decode (faster, less context).
  - `rolling_context`: decode a rolling audio window with prompt memory (more stable, more latency).
- `runtime.transcription_backend.context_window_seconds`: rolling window size used by `rolling_context`.
- `runtime.transcription_backend.context_prompt_chars`: prompt tail length fed into subsequent rolling decodes.

For high-stability Chinese live translation, start with:

- `stitching.enabled=true`
- `stitching.commit_lag_chunks=1` or `2`
- `stitching.flush_on_silence_ms=700` to `1200`
- `transcription_backend.mode=rolling_context`
- `transcription_backend.context_window_seconds=20` to `30`
