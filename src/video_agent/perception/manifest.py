"""Build the Evidence Manifest from a source file (PLAN_02 §3).

Cheap-perception by default: ffprobe metadata + one clip + (optional) silence
and scene passes. Heavy perceptual layers (faces, ASR, objects, music) are out
of scope for the MVP and degrade gracefully — their manifest fields stay empty.
"""

from __future__ import annotations

import hashlib
import os
from typing import Union

from video_agent.perception.probe import _fps, content_hash, ffprobe_json
from video_agent.perception.scenes import detect_scenes
from video_agent.perception.silences import detect_silences as _detect_silences
from video_agent.schema import (
    AudioStream,
    Clip,
    EvidenceManifest,
    Tracks,
    VideoStream,
)


def build_manifest(
    path: Union[str, list[str]],
    *,
    detect_silences_pass: bool = True,
    detect_scenes_pass: bool = False,
    detect_silences: bool | None = None,
) -> EvidenceManifest:
    # Back-compat alias so callers can pass ``detect_silences=...``.
    if detect_silences is not None:
        detect_silences_pass = detect_silences

    if isinstance(path, (list, tuple)):
        return _build_multi(list(path))

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    info = ffprobe_json(path)
    duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)

    video: list[VideoStream] = []
    audio: list[AudioStream] = []
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            video.append(
                VideoStream(
                    stream=int(s.get("index", 0)),
                    codec=str(s.get("codec_name", "unknown")),
                    w=int(s.get("width", 0)),
                    h=int(s.get("height", 0)),
                    fps=_fps(s.get("avg_frame_rate") or s.get("r_frame_rate")),
                )
            )
        elif s.get("codec_type") == "audio":
            audio.append(
                AudioStream(
                    stream=int(s.get("index", 0)),
                    codec=str(s.get("codec_name", "unknown")),
                    sr=int(s.get("sample_rate", 0) or 0),
                    ch=int(s.get("channels", 0) or 0),
                )
            )

    manifest = EvidenceManifest(
        project_hash=content_hash(path),
        duration_s=duration,
        tracks=Tracks(video=video, audio=audio),
        clips=[Clip(id="c0", source=os.path.basename(path), start=0.0, end=duration or 0.001)],
    )

    if detect_silences_pass and audio:
        manifest.silences = _detect_silences(path)
    if detect_scenes_pass and video:
        manifest.scenes = detect_scenes(path, duration)

    return manifest


def _build_multi(paths: list[str]) -> EvidenceManifest:
    """Build a multi-clip timeline manifest (one clip per source file)."""

    if not paths:
        raise ValueError("build_manifest needs at least one source")
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    clips: list[Clip] = []
    video: list[VideoStream] = []
    audio: list[AudioStream] = []
    total = 0.0
    digest = hashlib.sha256()
    for i, p in enumerate(paths):
        info = ffprobe_json(p)
        dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)
        clips.append(Clip(id=f"c{i}", source=os.path.basename(p), start=0.0, end=dur or 0.001))
        total += dur
        digest.update(content_hash(p).encode("utf-8"))
        if i == 0:  # representative tracks from the first clip
            for s in info.get("streams", []):
                if s.get("codec_type") == "video":
                    video.append(
                        VideoStream(
                            stream=int(s.get("index", 0)),
                            codec=str(s.get("codec_name", "unknown")),
                            w=int(s.get("width", 0)),
                            h=int(s.get("height", 0)),
                            fps=_fps(s.get("avg_frame_rate") or s.get("r_frame_rate")),
                        )
                    )
                elif s.get("codec_type") == "audio":
                    audio.append(
                        AudioStream(
                            stream=int(s.get("index", 0)),
                            codec=str(s.get("codec_name", "unknown")),
                            sr=int(s.get("sample_rate", 0) or 0),
                            ch=int(s.get("channels", 0) or 0),
                        )
                    )

    return EvidenceManifest(
        project_hash="sha256:" + digest.hexdigest(),
        duration_s=total,
        tracks=Tracks(video=video, audio=audio),
        clips=clips,
    )
