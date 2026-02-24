from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"

DEFAULT_RUNTIME_CONFIG: dict[str, Any] = {
    "capture_block_ms": 30,
    "max_queue_chunks": 6,
    "drop_policy": "drop_oldest",
    "inference_workers": 1,
    "vad_enabled": True,
    "stitching": {
        "enabled": True,
        "commit_lag_chunks": 1,
        "overlap_guard_ms": 250,
        "fuzzy_match_threshold": 0.65,
        "flush_on_silence_ms": 900,
    },
    "transcription_backend": {
        "mode": "chunk_cli",
        "context_window_seconds": 20.0,
        "context_prompt_chars": 200,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as fp:
        config = json.load(fp)

    runtime_cfg = config.get("runtime", {})
    config["runtime"] = _deep_merge(DEFAULT_RUNTIME_CONFIG, runtime_cfg)
    return config
