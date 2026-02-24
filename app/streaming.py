from __future__ import annotations

import queue
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd

from app.audio import rms, rms_per_channel, write_wav
from app.transcribe import RollingContextTranscriber, TranscriptionResult, transcribe_wav_result


@dataclass
class ChunkTask:
    chunk_index: int
    timestamp: str
    captured_at: float
    chunk_start_seconds: float
    audio: np.ndarray
    channel_rms: list[float]


@dataclass
class FlushTask:
    chunk_index: int
    timestamp: str
    captured_at: float


@dataclass
class StitchingConfig:
    enabled: bool
    commit_lag_chunks: int
    overlap_guard_ms: int
    fuzzy_match_threshold: float


@dataclass
class _PendingSegment:
    chunk_index: int
    start_seconds: float
    end_seconds: float
    text: str


class BoundaryStitcher:
    def __init__(self, cfg: StitchingConfig) -> None:
        self._cfg = cfg
        self._pending: deque[_PendingSegment] = deque()
        self._latest_chunk_index = -1
        self._committed_until_seconds = 0.0
        self._emitted_tail = ""
        self._tail_limit = 240

    def ingest(self, *, chunk_index: int, result: TranscriptionResult) -> list[str]:
        self._latest_chunk_index = max(self._latest_chunk_index, chunk_index)
        guard_seconds = max(0, self._cfg.overlap_guard_ms) / 1000.0
        if result.segments:
            for segment in result.segments:
                absolute_start = result.time_origin_seconds + segment.start_seconds
                absolute_end = result.time_origin_seconds + segment.end_seconds
                text = segment.text.strip()
                if not text:
                    continue
                if absolute_end <= self._committed_until_seconds + guard_seconds:
                    continue
                self._pending.append(
                    _PendingSegment(
                        chunk_index=chunk_index,
                        start_seconds=absolute_start,
                        end_seconds=absolute_end,
                        text=text,
                    )
                )
        elif result.text.strip():
            absolute_time = result.time_origin_seconds
            if absolute_time > self._committed_until_seconds + guard_seconds:
                self._pending.append(
                    _PendingSegment(
                        chunk_index=chunk_index,
                        start_seconds=absolute_time,
                        end_seconds=absolute_time,
                        text=result.text.strip(),
                    )
                )
        return self._flush(final=False)

    def flush_all(self) -> list[str]:
        return self._flush(final=True)

    def _flush(self, *, final: bool) -> list[str]:
        if final:
            commit_before_chunk = float("inf")
        else:
            commit_before_chunk = self._latest_chunk_index - max(0, self._cfg.commit_lag_chunks)

        committed: list[str] = []
        while self._pending:
            segment = self._pending[0]
            if not final and segment.chunk_index > commit_before_chunk:
                break
            self._pending.popleft()
            deduped = self._dedupe_against_tail(segment.text)
            if deduped:
                committed.append(deduped)
                self._emitted_tail = (self._emitted_tail + " " + deduped)[-self._tail_limit :]
            self._committed_until_seconds = max(self._committed_until_seconds, segment.end_seconds)
        return committed

    def _dedupe_against_tail(self, text: str) -> str:
        current = text.strip()
        if not current or not self._emitted_tail:
            return current
        matcher = SequenceMatcher(None, self._emitted_tail, current, autojunk=False)
        overlap = 0
        for block in matcher.get_matching_blocks():
            # Only keep suffix/prefix overlaps to avoid deleting mid-sentence substrings.
            if block.a + block.size == len(self._emitted_tail) and block.b == 0:
                overlap = max(overlap, block.size)
        if overlap == 0:
            return current
        required_ratio = max(0.0, min(1.0, self._cfg.fuzzy_match_threshold))
        if overlap / max(1, len(current)) < required_ratio:
            return current
        return current[overlap:].lstrip()


def _enqueue_with_drop_oldest(
    chunk_queue: queue.Queue[ChunkTask | FlushTask],
    task: ChunkTask | FlushTask,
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
    chunk_queue: queue.Queue[ChunkTask | FlushTask | None],
    sample_rate_hz: int,
    whisper_cpp_dir: str | Path,
    model_path: str | Path,
    language: str,
    translate: bool,
    stitching: StitchingConfig,
    transcription_backend: str,
    context_window_seconds: float,
    prompt_chars: int,
) -> None:
    stitcher = BoundaryStitcher(stitching)
    rolling_backend: RollingContextTranscriber | None = None
    if transcription_backend == "rolling_context":
        rolling_backend = RollingContextTranscriber(
            sample_rate_hz=sample_rate_hz,
            whisper_cpp_dir=whisper_cpp_dir,
            model_path=model_path,
            language=language,
            translate=translate,
            context_window_seconds=context_window_seconds,
            prompt_chars=prompt_chars,
        )

    while True:
        task = chunk_queue.get()
        if task is None:
            break
        if isinstance(task, FlushTask):
            if stitching.enabled:
                lines = stitcher.flush_all()
                for line in lines:
                    latency = time.perf_counter() - task.captured_at
                    print(f"[{task.timestamp}] {line} (silence-flush, latency={latency:.2f}s)")
            continue

        try:
            if rolling_backend is not None:
                result = rolling_backend.transcribe(
                    chunk_start_seconds=task.chunk_start_seconds,
                    audio=task.audio,
                )
            else:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    temp_path = Path(temp_file.name)
                write_wav(temp_path, sample_rate_hz, task.audio)
                try:
                    parsed = transcribe_wav_result(
                        whisper_cpp_dir=whisper_cpp_dir,
                        model_path=model_path,
                        input_wav=temp_path,
                        language=language,
                        translate=translate,
                    )
                finally:
                    temp_path.unlink(missing_ok=True)
                result = TranscriptionResult(
                    text=parsed.text,
                    segments=parsed.segments,
                    time_origin_seconds=task.chunk_start_seconds,
                )

            latency = time.perf_counter() - task.captured_at
            if stitching.enabled:
                lines = stitcher.ingest(chunk_index=task.chunk_index, result=result)
                if lines:
                    for line in lines:
                        print(f"[{task.timestamp}] {line} (latency={latency:.2f}s)")
            else:
                if result.text:
                    print(f"[{task.timestamp}] {result.text} (latency={latency:.2f}s)")
                else:
                    print(f"[{task.timestamp}] (no speech recognized, latency={latency:.2f}s)")
        except Exception as exc:
            print(f"[{task.timestamp}] (transcription error: {exc})")

    if stitching.enabled:
        final_lines = stitcher.flush_all()
        for line in final_lines:
            print(f"[flush] {line}")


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
    stitching_enabled: bool = True,
    stitching_commit_lag_chunks: int = 1,
    stitching_overlap_guard_ms: int = 250,
    stitching_fuzzy_match_threshold: float = 0.65,
    transcription_backend: str = "chunk_cli",
    context_window_seconds: float = 20.0,
    context_prompt_chars: int = 200,
    stitching_flush_on_silence_ms: int = 900,
) -> None:
    if overlap_seconds >= chunk_seconds:
        raise ValueError("overlap_seconds must be smaller than chunk_seconds")
    if max_queue_chunks < 1:
        raise ValueError("max_queue_chunks must be at least 1")
    if inference_workers < 1:
        raise ValueError("inference_workers must be at least 1")
    if drop_policy not in {"drop_oldest"}:
        raise ValueError("drop_policy must be 'drop_oldest'")
    if transcription_backend not in {"chunk_cli", "rolling_context"}:
        raise ValueError("transcription_backend must be 'chunk_cli' or 'rolling_context'")
    if context_window_seconds <= 0:
        raise ValueError("context_window_seconds must be > 0")
    if context_prompt_chars < 0:
        raise ValueError("context_prompt_chars must be >= 0")
    if stitching_flush_on_silence_ms < 0:
        raise ValueError("stitching_flush_on_silence_ms must be >= 0")

    stitching_cfg = StitchingConfig(
        enabled=stitching_enabled,
        commit_lag_chunks=max(0, stitching_commit_lag_chunks),
        overlap_guard_ms=max(0, stitching_overlap_guard_ms),
        fuzzy_match_threshold=max(0.0, min(1.0, stitching_fuzzy_match_threshold)),
    )
    if stitching_cfg.enabled and inference_workers > 1:
        print("Warning: stitching enabled requires ordered chunks; forcing inference_workers=1.")
        inference_workers = 1

    chunk_frames = int(sample_rate_hz * chunk_seconds)
    step_frames = int(sample_rate_hz * (chunk_seconds - overlap_seconds))
    block_frames = max(1, int(sample_rate_hz * capture_block_ms / 1000))
    max_ring_frames = max(chunk_frames * 3, chunk_frames + step_frames)

    raw_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks * 20)
    chunk_queue: queue.Queue[ChunkTask | FlushTask | None] = queue.Queue(maxsize=max_queue_chunks)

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
                "stitching": stitching_cfg,
                "transcription_backend": transcription_backend,
                "context_window_seconds": context_window_seconds,
                "prompt_chars": context_prompt_chars,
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
    total_frames_seen = 0
    silence_frames_since_speech = 0
    silence_flush_sent = False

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
                total_frames_seen += block.shape[0]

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
                        silence_frames_since_speech = 0
                        silence_flush_sent = False
                        task = ChunkTask(
                            chunk_index=iteration,
                            timestamp=timestamp,
                            captured_at=time.perf_counter(),
                            chunk_start_seconds=max(0.0, (total_frames_seen - chunk_frames) / sample_rate_hz),
                            audio=chunk.copy(),
                            channel_rms=channel_levels,
                        )
                        _enqueue_with_drop_oldest(
                            chunk_queue=chunk_queue,
                            task=task,
                            drop_policy=drop_policy,
                        )
                    else:
                        silence_frames_since_speech += step_frames
                        elapsed_silence_ms = int(silence_frames_since_speech * 1000 / sample_rate_hz)
                        if (
                            stitching_cfg.enabled
                            and not silence_flush_sent
                            and stitching_flush_on_silence_ms > 0
                            and elapsed_silence_ms >= stitching_flush_on_silence_ms
                        ):
                            flush_task = FlushTask(
                                chunk_index=iteration,
                                timestamp=timestamp,
                                captured_at=time.perf_counter(),
                            )
                            _enqueue_with_drop_oldest(
                                chunk_queue=chunk_queue,
                                task=flush_task,
                                drop_policy=drop_policy,
                            )
                            silence_flush_sent = True
                    iteration += 1
                    if max_iterations is not None and iteration >= max_iterations:
                        return
                    frames_since_emit -= step_frames
    finally:
        for _ in workers:
            chunk_queue.put(None)
        for worker in workers:
            worker.join(timeout=5)
