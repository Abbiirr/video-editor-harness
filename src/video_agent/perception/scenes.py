"""Scene-cut detection via ffmpeg's ``select=gt(scene,...)`` (PLAN_02 §3.2).

A lightweight stand-in for PySceneDetect/TransNetV2: good enough to give the
planner a sense of pacing without pulling in heavy deps. Optional by design.
"""

from __future__ import annotations

import re
import subprocess

from video_agent.schema import Scene

_PTS_RE = re.compile(r"pts_time:([0-9.]+)")


def parse_scene_times(stderr: str) -> list[float]:
    return [float(m.group(1)) for m in _PTS_RE.finditer(stderr)]


def detect_scenes(path: str, duration: float, *, threshold: float = 0.4) -> list[Scene]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i",
            path,
            "-filter_complex",
            f"select='gt(scene,{threshold})',showinfo",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    times = [0.0] + sorted(parse_scene_times(proc.stderr))
    scenes: list[Scene] = []
    for i, start in enumerate(times):
        end = times[i + 1] if i + 1 < len(times) else duration
        if end > start:
            scenes.append(Scene(id=f"s{i}", start=start, end=end, method="ffmpeg.scene"))
    return scenes
