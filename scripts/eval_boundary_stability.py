from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\s*(?P<text>.*?)(?:\s+\(latency=(?P<lat>[\d.]+)s\))?$")


@dataclass(frozen=True)
class Entry:
    timestamp: str
    text: str
    latency_seconds: float | None


def parse_entries(path: Path) -> list[Entry]:
    entries: list[Entry] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = LINE_RE.match(stripped)
        if not match:
            continue
        text = match.group("text").strip()
        if not text or text.startswith("("):
            continue
        latency = match.group("lat")
        entries.append(
            Entry(
                timestamp=match.group("ts"),
                text=text,
                latency_seconds=float(latency) if latency is not None else None,
            )
        )
    return entries


def _longest_suffix_prefix_overlap(previous: str, current: str) -> int:
    matcher = SequenceMatcher(None, previous, current, autojunk=False)
    overlap = 0
    for block in matcher.get_matching_blocks():
        if block.a + block.size == len(previous) and block.b == 0:
            overlap = max(overlap, block.size)
    return overlap


def summarize(entries: list[Entry]) -> dict[str, float]:
    if not entries:
        return {
            "entries": 0.0,
            "duplicate_line_rate": 0.0,
            "boundary_overlap_rate": 0.0,
            "mean_overlap_chars": 0.0,
            "mean_latency_seconds": 0.0,
        }

    duplicate_pairs = 0
    overlap_pairs = 0
    overlap_total = 0
    pair_count = 0
    latencies = [entry.latency_seconds for entry in entries if entry.latency_seconds is not None]

    for idx in range(1, len(entries)):
        pair_count += 1
        previous = entries[idx - 1].text
        current = entries[idx].text
        if previous == current:
            duplicate_pairs += 1
        overlap = _longest_suffix_prefix_overlap(previous, current)
        if overlap > 0:
            overlap_pairs += 1
            overlap_total += overlap

    mean_overlap = overlap_total / overlap_pairs if overlap_pairs else 0.0
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    return {
        "entries": float(len(entries)),
        "duplicate_line_rate": duplicate_pairs / max(1, pair_count),
        "boundary_overlap_rate": overlap_pairs / max(1, pair_count),
        "mean_overlap_chars": mean_overlap,
        "mean_latency_seconds": mean_latency,
    }


def print_summary(name: str, metrics: dict[str, float]) -> None:
    print(f"{name}:")
    print(f"  entries={int(metrics['entries'])}")
    print(f"  duplicate_line_rate={metrics['duplicate_line_rate']:.3f}")
    print(f"  boundary_overlap_rate={metrics['boundary_overlap_rate']:.3f}")
    print(f"  mean_overlap_chars={metrics['mean_overlap_chars']:.2f}")
    print(f"  mean_latency_seconds={metrics['mean_latency_seconds']:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-chunk duplication/overlap in live transcription logs."
    )
    parser.add_argument("--baseline", required=True, help="Baseline log file")
    parser.add_argument("--candidate", help="Candidate log file to compare")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_entries = parse_entries(Path(args.baseline))
    baseline_metrics = summarize(baseline_entries)
    print_summary("baseline", baseline_metrics)

    if args.candidate:
        candidate_entries = parse_entries(Path(args.candidate))
        candidate_metrics = summarize(candidate_entries)
        print_summary("candidate", candidate_metrics)
        print("delta (candidate - baseline):")
        for key in (
            "duplicate_line_rate",
            "boundary_overlap_rate",
            "mean_overlap_chars",
            "mean_latency_seconds",
        ):
            delta = candidate_metrics[key] - baseline_metrics[key]
            print(f"  {key}={delta:+.3f}")


if __name__ == "__main__":
    main()
