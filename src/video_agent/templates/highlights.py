"""Highlight extraction (PLAN_02 §5.3 clip_highlights_for_shorts).

Deterministic acoustic scoring: a window's score is its *speech density* — the
fraction of the window that is NOT silence. This is honestly a heuristic, not
semantic highlight detection (that needs ASR + an LLM over the transcript), but
it reliably surfaces the talkiest, least-dead-air windows and is fully testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from video_agent.schema import ChangeRequest, EvidenceManifest
from video_agent.templates.intents import _build


@dataclass
class Highlight:
    start: float
    end: float
    score: float


def _speech_density(manifest: EvidenceManifest, start: float, end: float) -> float:
    span = end - start
    if span <= 0:
        return 0.0
    silent = 0.0
    for z in manifest.silences:
        a = max(start, z.start)
        b = min(end, z.end)
        if b > a:
            silent += b - a
    return 1.0 - silent / span


def score_highlights(
    manifest: EvidenceManifest,
    *,
    length: float = 60.0,
    k: int = 5,
    step: Optional[float] = None,
) -> list[Highlight]:
    """Top-``k`` non-overlapping windows of ~``length`` s, ranked by speech density."""

    dur = manifest.duration_s
    length = min(length, dur)
    if length <= 0:
        return []
    if step is None:
        step = max(1.0, length / 2.0)

    candidates: list[tuple[float, float]] = []
    t = 0.0
    while t + length <= dur + 1e-6:
        candidates.append((t, t + length))
        t += step
    if not candidates:
        candidates = [(0.0, dur)]

    scored = [(s, e, _speech_density(manifest, s, e)) for s, e in candidates]
    # Greedy: highest score first (ties → earliest), non-overlapping.
    scored.sort(key=lambda x: (-x[2], x[0]))
    chosen: list[tuple[float, float, float]] = []
    for s, e, sc in scored:
        if all(e <= cs or s >= ce for cs, ce, _ in chosen):
            chosen.append((s, e, sc))
        if len(chosen) >= k:
            break
    chosen.sort(key=lambda x: x[0])  # chronological
    return [Highlight(start=s, end=e, score=sc) for s, e, sc in chosen]


def _vertical_crop_box(manifest: EvidenceManifest) -> dict[str, int]:
    if manifest.tracks.video:
        w, h = manifest.tracks.video[0].w, manifest.tracks.video[0].h
    else:
        w, h = 1920, 1080
    crop_w = min(w, int(round(h * 9 / 16)))
    crop_w -= crop_w % 2
    return {"x": (w - crop_w) // 2, "y": 0, "w": crop_w, "h": h}


def _highlight_cr(
    manifest: EvidenceManifest, h: Highlight, caption: Optional[str]
) -> ChangeRequest:
    ops: list[dict[str, Any]] = [
        {"op": "trim", "clip_id": "c0", "in": h.start, "out": h.end},
        {"op": "crop", "clip_id": "c0", "box": _vertical_crop_box(manifest)},
    ]
    if caption:
        ops.append(
            {"op": "caption", "clip_id": "c0", "text": caption, "t": 0.0,
             "duration": min(3.0, h.end - h.start)}
        )
    return _build("clip_highlights_for_shorts", manifest, ops)


def clip_highlights_for_shorts(
    manifest: EvidenceManifest,
    *,
    rank: int = 0,
    length: float = 60.0,
    caption: Optional[str] = None,
) -> ChangeRequest:
    """A single vertical short for the ``rank``-th best highlight (0 = best)."""

    hs = score_highlights(manifest, length=length, k=max(1, rank + 1))
    if not hs:
        # Degenerate (no usable window) → fall back to the whole clip.
        hs = [Highlight(0.0, manifest.duration_s, 0.0)]
    h = hs[min(rank, len(hs) - 1)]
    return _highlight_cr(manifest, h, caption)


def highlight_plan(
    manifest: EvidenceManifest,
    *,
    k: int = 5,
    length: float = 60.0,
    caption: Optional[str] = None,
) -> list[ChangeRequest]:
    """K vertical-short CRs, one per highlight (PLAN_02 'pull 5 best clips')."""

    return [_highlight_cr(manifest, h, caption) for h in score_highlights(manifest, length=length, k=k)]
