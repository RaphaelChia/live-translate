from __future__ import annotations

import queue
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

from app.audio import rms, rms_per_channel, write_wav
from app.transcribe import transcribe_wav


@dataclass
class ChunkTask:
    timestamp: str
    captured_at: float
    audio: np.ndarray
    channel_rms: list[float]


def _enqueue_with_drop_oldest(
    chunk_queue: queue.Queue[ChunkTask],
    task: ChunkTask,
    drop_policy: str,
) -> None:
    if drop_policy != "drop_oldest":
        chunk_queue.put(task)
        return
    if not chunk_queue.full():
        chunk_queue.put(task)
        return
    try:
        chunk_queue.get_nowait()
    except queue.Empty:
        pass
    chunk_queue.put(task)


def _transcription_worker(
    *,
    chunk_queue: queue.Queue[ChunkTask | None],
    sample_rate_hz: int,
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    language: str,
    translate: bool,
) -> None:
    while True:
        task = chunk_queue.get()
        if task is None:
            break

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            write_wav(temp_path, sample_rate_hz, task.audio)
            text = transcribe_wav(
                whisper_cpp_dir=whisper_cpp_dir,
                model_path=model_path,
                input_wav=temp_path,
                language=language,
                translate=translate,
            )
            latency = time.perf_counter() - task.captured_at
            if text:
                # print(f"[{task.timestamp}] {text} (latency={latency:.2f}s)")
                print(f"[{task.timestamp}] {text}")
            else:
                print(f"[{task.timestamp}] (no speech recognized, latency={latency:.2f}s)")
        except Exception as exc:
            print(f"[{task.timestamp}] (transcription error: {exc})")
        finally:
            temp_path.unlink(missing_ok=True)


def live_transcribe_loop(
    *,
    device_index: int,
    sample_rate_hz: int,
    channels: int,
    chunk_seconds: float,
    overlap_seconds: float,
    silence_rms_threshold: float,
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    language: str,
    translate: bool,
    max_iterations: int | None = None,
    capture_block_ms: int = 30,
    max_queue_chunks: int = 6,
    drop_policy: str = "drop_oldest",
    inference_workers: int = 1,
) -> None:
    if overlap_seconds >= chunk_seconds:
        raise ValueError("overlap_seconds must be smaller than chunk_seconds")
    if max_queue_chunks < 1:
        raise ValueError("max_queue_chunks must be at least 1")
    if inference_workers < 1:
        raise ValueError("inference_workers must be at least 1")
    if drop_policy not in {"drop_oldest"}:
        raise ValueError("drop_policy must be 'drop_oldest'")

    chunk_frames = int(sample_rate_hz * chunk_seconds)
    step_frames = int(sample_rate_hz * (chunk_seconds - overlap_seconds))
    block_frames = max(1, int(sample_rate_hz * capture_block_ms / 1000))
    max_ring_frames = max(chunk_frames * 3, chunk_frames + step_frames)

    raw_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks * 20)
    chunk_queue: queue.Queue[ChunkTask | None] = queue.Queue(maxsize=max_queue_chunks)

    workers: list[threading.Thread] = []
    for idx in range(inference_workers):
        worker = threading.Thread(
            target=_transcription_worker,
            kwargs={
                "chunk_queue": chunk_queue,
                "sample_rate_hz": sample_rate_hz,
                "whisper_cpp_dir": whisper_cpp_dir,
                "model_path": model_path,
                "language": language,
                "translate": translate,
            },
            daemon=True,
            name=f"transcriber-{idx + 1}",
        )
        worker.start()
        workers.append(worker)

    def _capture_callback(indata: np.ndarray, _frames: int, _time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            print(f"(capture warning: {status})")
        try:
            raw_queue.put_nowait(indata.copy())
        except queue.Full:
            try:
                raw_queue.get_nowait()
            except queue.Empty:
                pass
            raw_queue.put_nowait(indata.copy())

    ring_blocks: deque[np.ndarray] = deque()
    ring_frames = 0
    frames_since_emit = 0
    iteration = 0

    try:
        with sd.InputStream(
            samplerate=sample_rate_hz,
            blocksize=block_frames,
            channels=channels,
            dtype="float32",
            device=device_index,
            callback=_capture_callback,
        ):
            while True:
                try:
                    block = raw_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                ring_blocks.append(block)
                ring_frames += block.shape[0]
                frames_since_emit += block.shape[0]

                while ring_frames > max_ring_frames and ring_blocks:
                    removed = ring_blocks.popleft()
                    ring_frames -= removed.shape[0]

                while ring_frames >= chunk_frames and frames_since_emit >= step_frames:
                    merged = np.concatenate(list(ring_blocks), axis=0)
                    chunk = merged[-chunk_frames:, :]
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    chunk_rms = rms(chunk)
                    channel_levels = rms_per_channel(chunk)
                    # if chunk_rms < silence_rms_threshold:
                    #     levels = ", ".join(f"ch{idx + 1}={value:.4f}" for idx, value in enumerate(channel_levels))
                    #     print(f"[{timestamp}] (silence, rms={chunk_rms:.5f}, {levels})")
                    if chunk_rms >= silence_rms_threshold:
                        task = ChunkTask(
                            timestamp=timestamp,
                            captured_at=time.perf_counter(),
                            audio=chunk.copy(),
                            channel_rms=channel_levels,
                        )
                        _enqueue_with_drop_oldest(
                            chunk_queue=chunk_queue,
                            task=task,
                            drop_policy=drop_policy,
                        )
                    iteration += 1
                    if max_iterations is not None and iteration >= max_iterations:
                        return
                    frames_since_emit -= step_frames
    finally:
        for _ in workers:
            chunk_queue.put(None)
        for worker in workers:
            worker.join(timeout=5)
