"""Silence detection via ffmpeg ``silencedetect`` — cheap on CPU (PLAN_02 §3.2)."""

from __future__ import annotations

import re
import subprocess

from video_agent.schema import Silence

_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def parse_silencedetect(stderr: str) -> list[Silence]:
    """Parse ffmpeg silencedetect stderr into completed silence spans.

    A span is only reported once both its start and end are seen, so a silence
    that runs to EOF (start with no end) is ignored rather than guessed.
    """

    spans: list[Silence] = []
    pending_start: float | None = None
    for line in stderr.splitlines():
        m = _START_RE.search(line)
        if m:
            pending_start = float(m.group(1))
            continue
        m = _END_RE.search(line)
        if m and pending_start is not None:
            spans.append(Silence(start=pending_start, end=float(m.group(1))))
            pending_start = None
    return spans


def detect_silences(path: str, *, noise_db: float = -30.0, min_dur: float = 0.5) -> list[Silence]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i",
            path,
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_dur}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    # silencedetect logs to stderr.
    return parse_silencedetect(proc.stderr)
