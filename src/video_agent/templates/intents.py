"""Named intent templates — the agent's pre-validated 'starter moves' (§5.3).

Each template is a pure function: ``(manifest, **params) -> ChangeRequest``. They
encode tested editing recipes as CR skeletons so the planner picks a template and
fills slots rather than authoring a filtergraph from scratch.
"""

from __future__ import annotations

from typing import Any, Optional

from video_agent.schema import ChangeRequest, EvidenceManifest


def _build(intent: str, manifest: EvidenceManifest, ops: list[dict[str, Any]]) -> ChangeRequest:
    """Build a CR from op dicts, validating them into typed op models."""

    return ChangeRequest.model_validate(
        {
            "version": "1.0",
            "intent": intent,
            "project_hash": manifest.project_hash,
            "sensitivity": manifest.sensitivity,
            "ops": ops,
        }
    )


def _silence_segments(manifest: EvidenceManifest) -> list[dict[str, Any]]:
    """Detected silence spans as drop segments, clamped to the clip and guarded.

    silencedetect can report an end slightly past the container duration, so each
    span is clamped to ``[0, duration]``. If removing the silences would leave
    almost nothing (a clip that is essentially all silence), drop nothing — a
    near-empty render is never the intent.
    """

    dur = manifest.duration_s
    segments: list[dict[str, Any]] = []
    removed = 0.0
    for s in manifest.silences:
        start = max(0.0, s.start)
        end = min(s.end, dur)
        if start < end:
            segments.append({"start": start, "end": end})
            removed += end - start
    if dur - removed < 0.5:
        return []
    return segments


def polish_lecture_for_youtube(
    manifest: EvidenceManifest,
    *,
    target_lufs: float = -16.0,
    caption: Optional[str] = None,
) -> ChangeRequest:
    ops: list[dict[str, Any]] = []
    segments = _silence_segments(manifest)
    if segments:
        ops.append({"op": "remove_segments", "clip_id": "c0", "segments": segments})
    ops.append({"op": "color", "clip_id": "c0", "lut": "neutral"})
    ops.append({"op": "normalize_audio", "target_lufs": target_lufs})
    if caption:
        ops.append(
            {"op": "caption", "clip_id": "c0", "text": caption, "t": 0.0,
             "duration": min(4.0, manifest.duration_s)}
        )
    return _build("polish_lecture_for_youtube", manifest, ops)


def clip_for_shorts(
    manifest: EvidenceManifest,
    *,
    start: float = 0.0,
    length: float = 60.0,
    caption: Optional[str] = None,
) -> ChangeRequest:
    out = min(start + length, manifest.duration_s)
    # Center-crop to 9:16 inside the source frame.
    if manifest.tracks.video:
        w, h = manifest.tracks.video[0].w, manifest.tracks.video[0].h
    else:
        w, h = 1920, 1080
    crop_w = min(w, int(round(h * 9 / 16)))
    crop_w -= crop_w % 2
    crop_x = (w - crop_w) // 2
    ops: list[dict] = [
        {"op": "trim", "clip_id": "c0", "in": start, "out": out},
        {"op": "crop", "clip_id": "c0", "box": {"x": crop_x, "y": 0, "w": crop_w, "h": h}},
    ]
    if caption:
        ops.append(
            {"op": "caption", "clip_id": "c0", "text": caption, "t": 0.0, "duration": min(3.0, out - start)}
        )
    return _build("clip_for_shorts", manifest, ops)


def quick_caption(
    manifest: EvidenceManifest, text: str, *, t: float = 0.0, duration: Optional[float] = None
) -> ChangeRequest:
    if duration is None:
        duration = min(4.0, max(0.5, manifest.duration_s - t))
    return _build(
        "quick_caption",
        manifest,
        [{"op": "caption", "clip_id": "c0", "text": text, "t": t, "duration": duration}],
    )


def make_me_a_trailer(
    manifest: EvidenceManifest, *, transition_type: str = "xfade", duration: float = 0.5
) -> ChangeRequest:
    """Cross-cut all clips of a multi-clip project into one trailer (PLAN_02 §8.1).

    Needs a multi-clip manifest (``build_manifest([clip1, clip2, ...])``).
    """

    clips = manifest.clips
    if len(clips) < 2:
        raise ValueError("make_me_a_trailer needs at least 2 clips")
    ops: list[dict[str, Any]] = [
        {"op": "transition", "from": clips[i].id, "to": clips[i + 1].id,
         "type": transition_type, "duration": duration}
        for i in range(len(clips) - 1)
    ]
    return _build("make_me_a_trailer", manifest, ops)


def interview_to_article(
    manifest: EvidenceManifest, *, target_lufs: float = -16.0
) -> ChangeRequest:
    """Turn a diarized interview into a chaptered, normalized cut (§5.3).

    Emits one ``chapter`` marker per speaker turn (from the diarized transcript)
    so the output is navigable as an article-style read, then normalizes audio.
    Falls back to a single chapter at t=0 when no transcript is present.
    """

    ops: list[dict[str, Any]] = []
    last_speaker: Optional[str] = None
    for seg in manifest.transcript:
        speaker = seg.speaker or "Speaker"
        if speaker != last_speaker:
            ops.append({"op": "chapter", "t": max(0.0, seg.start), "title": speaker})
            last_speaker = speaker
    if not ops:
        ops.append({"op": "chapter", "t": 0.0, "title": "Interview"})
    ops.append({"op": "normalize_audio", "target_lufs": target_lufs})
    return _build("interview_to_article", manifest, ops)


def livestream_vod_to_chapters(
    manifest: EvidenceManifest,
    *,
    interval_s: float = 300.0,
    target_lufs: float = -16.0,
) -> ChangeRequest:
    """Chapter a long VOD at fixed intervals, drop the waiting room, normalize.

    Leading silence (the pre-show "waiting room") is dropped via
    ``remove_segments``; chapter markers are placed every ``interval_s`` seconds
    (default 5 min) across the duration; audio is normalized.
    """

    ops: list[dict[str, Any]] = []
    segments = _silence_segments(manifest)
    if segments:
        ops.append({"op": "remove_segments", "clip_id": "c0", "segments": segments})

    dur = manifest.duration_s
    t = 0.0
    idx = 1
    while t < dur:
        ops.append({"op": "chapter", "t": t, "title": f"Part {idx}"})
        t += interval_s
        idx += 1

    ops.append({"op": "normalize_audio", "target_lufs": target_lufs})
    return _build("livestream_vod_to_chapters", manifest, ops)


def tighten(manifest: EvidenceManifest, *, target_lufs: float = -16.0) -> ChangeRequest:
    ops: list[dict[str, Any]] = []
    segments = _silence_segments(manifest)
    if segments:
        ops.append({"op": "remove_segments", "clip_id": "c0", "segments": segments})
    ops.append({"op": "normalize_audio", "target_lufs": target_lufs})
    return _build("tighten", manifest, ops)


TEMPLATES = {
    "polish_lecture_for_youtube": polish_lecture_for_youtube,
    "clip_for_shorts": clip_for_shorts,
    "quick_caption": lambda m, **kw: quick_caption(m, kw.pop("text", "Caption"), **kw),
    "tighten": tighten,
    "interview_to_article": interview_to_article,
    "livestream_vod_to_chapters": livestream_vod_to_chapters,
}


def list_templates() -> list[str]:
    return sorted(TEMPLATES)
