# Live Translate

Near-real-time audio transcription and translation pipeline built on `whisper.cpp`.

## What this project does

- Captures audio from a selected input device.
- Splits incoming audio into overlapping chunks.
- Runs chunk transcription with `whisper.cpp`.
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

## Configuration

Edit `configs/default.json` for:

- input device selection (`audio.preferred_input_device`, `audio.fallback_input_device`)
- sample rate / channels / chunk overlap
- language and translation toggle (`transcription.language`, `transcription.translate`)
- queue and worker tuning under `runtime`

## Git and first push

If this directory is not connected to a remote yet:

```bash
git init
git add .
git commit -m "Initial commit: live translate pipeline"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
