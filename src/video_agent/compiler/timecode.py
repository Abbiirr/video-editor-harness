"""Timecode parsing for Change Request fields."""

from __future__ import annotations


def parse_timecode(value: str | float | int) -> float:
    """Parse a timecode into seconds.

    Accepts ``HH:MM:SS.mmm``, ``MM:SS.mmm``, or a bare seconds value (str/number).
    """

    if isinstance(value, (int, float)):
        return float(value)
    s = value.strip()
    if ":" not in s:
        return float(s)
    parts = s.split(":")
    if len(parts) > 3:
        raise ValueError(f"invalid timecode: {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + float(part)
    return seconds
