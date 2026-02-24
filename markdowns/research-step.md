# Local Live Translation App - Research + Build Plan

## Goal
Build a local (on-device) live translation app on macOS that can:
- capture microphone audio and system audio simultaneously,
- transcribe speech in near real time,
- optionally translate to a target language,
- display output cleanly (CLI first, UI later).

## Recommended Stack (Validated)
- Audio routing: `BlackHole (2ch)` (good for MVP; consider 16ch later)
- AI engine: `whisper.cpp` (excellent for Apple Silicon)
- Orchestration language: `Python 3.11+`
- Audio capture libs: prefer `sounddevice`; `PyAudio` also works
- Optional translation (for non-English targets): separate translation model/API

## End-to-End Build Plan

### 1) macOS Audio Routing Setup (Audio MIDI Setup) [Do this first]
Configure macOS so your app can receive:
- Mic input
- System output (via BlackHole)
- Optional monitoring so you can still hear system sound

### 2) Python Environment + Dependencies
- Create virtual env
- Install `numpy`, `sounddevice` (or `pyaudio`), `rich`/`typer` (optional CLI UX)
- Add config file for device IDs, sample rate, chunk size

### 3) whisper.cpp Install + Model Setup
- Build with Apple Silicon acceleration
- Download `tiny/base/small` model depending on latency target
- Validate with a short test WAV

### 4) Real-Time Audio Pipeline
- Device discovery and selection (mic + BlackHole)
- Stream reader and ring buffer
- Voice activity detection (VAD) to skip silence
- Chunking strategy (0.5-2.0s windows + overlap)

### 5) Inference + Optional Translation
- Feed chunks to whisper.cpp incrementally
- Output partial + final transcript lines
- If needed, run translation post-step for non-English target language

### 6) Output UX + Reliability
- Add source tags (`mic` / `system`)
- Add timestamps
- Add robust error handling for device disconnect / sample mismatch
- Later: subtitle overlay / OBS integration

---

## Step 1 (Detailed): Audio MIDI Setup on macOS

### Why this step matters
BlackHole is installed, but you still need virtual device routing so:
- your app can capture system audio,
- and you can still monitor (hear) audio normally.

### A. Open Audio MIDI Setup
1. Press `Cmd + Space`, type `Audio MIDI Setup`, open it.
2. In menu bar, click `Window -> Show Audio Devices` if devices are not visible.

### B. Verify BlackHole appears
1. In the left panel, confirm you see `BlackHole 2ch`.
2. Click `BlackHole 2ch` and ensure format is `48,000 Hz` (2ch, usually 32-bit float).

### C. Create a Multi-Output Device (to hear audio + feed BlackHole)
1. Click `+` (bottom-left) -> `Create Multi-Output Device`.
2. Rename it to: `Output + BlackHole`.
3. In the right panel, check:
   - your normal output device (e.g., `MacBook Pro Speakers` or headphones)
   - `BlackHole 2ch`
4. Set sample rate to `48,000 Hz` for this device.
5. Enable **Drift Correction** on non-clock-master device(s), typically BlackHole or speakers depending on clock source.

Result: system audio can go both to your ears and to BlackHole.

### D. Create an Aggregate Device (for mic + BlackHole capture in one stream)
1. Click `+` -> `Create Aggregate Device`.
2. Rename it to: `LiveTranslate Input`.
3. In member devices, check:
   - your `Microphone` input device
   - `BlackHole 2ch`
4. Set sample rate to `48,000 Hz`.
5. Enable Drift Correction on the device that is not the clock source.

Result: your script can read one combined input containing mic + system channels.

### E. Route macOS output to the new Multi-Output Device
1. Open `System Settings -> Sound -> Output`.
2. Select `Output + BlackHole` as output device.

Now any app audio should be sent to both speakers and BlackHole.

### F. Quick validation checklist
- You can hear normal system audio.
- BlackHole input meters move when system audio plays.
- Aggregate device shows active channels for mic + BlackHole.
- All participating devices show `48,000 Hz`.

### G. Common issues and fixes
- No sound from speakers:
  - Recheck Multi-Output includes speaker device and is selected in system output.
- Crackle / drift / desync:
  - Ensure all devices use `48,000 Hz`.
  - Revisit Drift Correction settings.
- App cannot see device:
  - Restart app after device creation.
  - Confirm mic permission for Terminal/Python in Privacy settings.

---

## Step 2 Preview (next)
In Step 2, set up Python project structure and install minimal dependencies, then run a device-list script to confirm your code can see:
- microphone device,
- BlackHole,
- aggregate input device.

---

## Live Translation Model Guidance (Chinese -> English)
- Use multilingual models (`ggml-*.bin`) for Chinese input. Do not use `.en` models.
- For real-time translation, default to `medium` multilingual (`ggml-medium.bin`).
- Use `large-v3` when accuracy is top priority and you can accept higher latency.
- Keep config as:
  - `transcription.language = "zh"`
  - `transcription.translate = true`
- Benchmark on your own machine/audio before finalizing defaults:
  - `python -m scripts.benchmark_models --wav vendor/whisper.cpp/samples/jfk.wav`
