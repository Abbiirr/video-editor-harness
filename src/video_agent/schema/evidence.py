"""Evidence Manifest (PLAN_02 §3.1).

The planner is given a text-first, low-resolution, evidence-hash-referenced
view of the project — never raw pixels. This module is the typed container for
that perception output. Heavy perceptual layers (faces, objects, ASR, music)
are all optional: a manifest for a landscape timelapse can legitimately carry
only ``clips`` and ``silences``.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Clip(_M):
    """An addressable source clip. For the MVP one input file == one clip."""

    id: str
    source: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class VideoStream(_M):
    stream: int
    codec: str
    w: int
    h: int
    fps: float


class AudioStream(_M):
    stream: int
    codec: str
    sr: int
    ch: int


class Tracks(_M):
    video: list[VideoStream] = Field(default_factory=list)
    audio: list[AudioStream] = Field(default_factory=list)


class Scene(_M):
    id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    method: str = "ffmpeg.scene"


class Silence(_M):
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class TranscriptSegment(_M):
    speaker: Optional[str] = None
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    lang: Optional[str] = None


class OnScreenText(_M):
    text: str
    t: float = Field(ge=0)
    duration: float = Field(ge=0)


class MusicSpan(_M):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    type: str = "score"
    bpm_est: Optional[float] = None


class Keyframe(_M):
    t: float = Field(ge=0)
    thumb_hash: Optional[str] = None


class EvidenceManifest(_M):
    project_hash: str
    duration_s: float = Field(ge=0)
    sensitivity: str = "internal"
    tracks: Tracks = Field(default_factory=Tracks)
    clips: list[Clip] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    silences: list[Silence] = Field(default_factory=list)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    on_screen_text: list[OnScreenText] = Field(default_factory=list)
    music: list[MusicSpan] = Field(default_factory=list)
    keyframes: list[Keyframe] = Field(default_factory=list)

    def clip_ids(self) -> set[str]:
        return {c.id for c in self.clips}

    def clip(self, clip_id: str) -> Optional[Clip]:
        for c in self.clips:
            if c.id == clip_id:
                return c
        return None
