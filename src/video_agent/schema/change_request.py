"""Typed Change Request (CR) — the agent's entire API surface (PLAN_02 §2.2).

The op grammar is small, closed, and fully typed. LLMs are good at emitting JSON
and bad at authoring 2000-line filtergraphs, so the CR is the *only* thing the
planner is allowed to author. Every op model forbids extra fields, so a CR can
never smuggle a ``shell``, ``path``, or ``command`` field past the schema.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class _Op(BaseModel):
    """Base for every op: forbid unknown fields, allow alias + field name."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class Word(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: float = Field(ge=0)
    w: str


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: float = Field(ge=0)
    end: float = Field(gt=0)


# --- structural ops -------------------------------------------------------


class CutOp(_Op):
    op: Literal["cut"]
    source_in: str
    source_out: str


class TrimOp(_Op):
    """Keep the [in, out] window (seconds) of the clip's timeline."""

    op: Literal["trim"]
    clip_id: str
    in_: float = Field(alias="in", ge=0)
    out: float = Field(gt=0)


class SpeedOp(_Op):
    op: Literal["speed"]
    clip_id: str
    rate: float = Field(gt=0)


class RemoveSegmentsOp(_Op):
    """Drop the listed spans (e.g. silences/dead air) and re-time the remainder."""

    op: Literal["remove_segments"]
    clip_id: str
    segments: list[Segment] = Field(default_factory=list)


class CropOp(_Op):
    op: Literal["crop"]
    clip_id: str
    box: Box


class ZoomOp(_Op):
    op: Literal["zoom"]
    clip_id: str
    scale: float = Field(gt=0)
    anchor: str = "center"
    t: float = Field(default=0.0, ge=0)
    duration: float = Field(gt=0)


class PanOp(_Op):
    """Ken Burns pan/zoom inside a frame."""

    op: Literal["pan"]
    clip_id: str
    from_scale: float = Field(default=1.0, gt=0)
    to_scale: float = Field(default=1.2, gt=0)
    duration: float = Field(gt=0)


# --- graphics / text ------------------------------------------------------


class CaptionOp(_Op):
    op: Literal["caption"]
    clip_id: str
    text: str
    style: str = "static"
    t: float = Field(default=0.0, ge=0)
    duration: Optional[float] = Field(default=None, gt=0)
    words: Optional[list[Word]] = None


class CalloutOp(_Op):
    op: Literal["callout"]
    clip_id: str
    shape: str
    target: str


class OverlayOp(_Op):
    op: Literal["overlay"]
    clip_id: str
    layer: str
    position: str = "tr"
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)


class ColorOp(_Op):
    op: Literal["color"]
    clip_id: str
    lut: str


# --- transitions / composition -------------------------------------------


class TransitionOp(_Op):
    op: Literal["transition"]
    from_: str = Field(alias="from")
    to: str
    type: str = "xfade"
    duration: float = Field(gt=0)


class BrollOp(_Op):
    op: Literal["broll"]
    in_: str = Field(alias="in")
    out: str
    query: str
    # Optional local asset path: when set, the op renders as a top-layer overlay
    # over [in, out]; when absent, broll stays a parse-only "find me an asset" stub.
    source: Optional[str] = None


# --- audio ----------------------------------------------------------------


class MusicDuckOp(_Op):
    op: Literal["music_duck"]
    track: str
    below: str
    ratio_db: float


class NormalizeAudioOp(_Op):
    op: Literal["normalize_audio"]
    target_lufs: float = -16.0


class ChapterOp(_Op):
    op: Literal["chapter"]
    t: float = Field(ge=0)
    title: str


# --- audio/video offset (J/L cuts) ---------------------------------------


class JCutOp(_Op):
    """J-cut: lead the clip's audio in early (audio precedes picture).

    Realised as an ``adelay`` of the rest of the audio so the cut's audio is
    heard ``lead_seconds`` before its video.
    """

    op: Literal["jcut"]
    clip_id: str
    lead_seconds: float = Field(gt=0)


class LCutOp(_Op):
    """L-cut: trail the clip's audio out late (audio lingers past picture).

    Realised as an ``adelay`` that holds the audio ``trail_seconds`` after the
    video has cut away.
    """

    op: Literal["lcut"]
    clip_id: str
    trail_seconds: float = Field(gt=0)


AnyOp = Annotated[
    Union[
        CutOp,
        TrimOp,
        SpeedOp,
        RemoveSegmentsOp,
        CropOp,
        ZoomOp,
        PanOp,
        CaptionOp,
        CalloutOp,
        OverlayOp,
        ColorOp,
        TransitionOp,
        BrollOp,
        MusicDuckOp,
        NormalizeAudioOp,
        ChapterOp,
        JCutOp,
        LCutOp,
    ],
    Field(discriminator="op"),
]


class ChangeRequest(BaseModel):
    """A single, declarative, content-addressable edit step."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    version: str = "1.0"
    intent: Optional[str] = None
    project_hash: str
    sensitivity: str = "internal"
    ops: list[AnyOp] = Field(default_factory=list)


def parse_change_request(payload: dict) -> ChangeRequest:
    """Validate an untrusted dict (e.g. straight from the LLM) into a CR."""

    return ChangeRequest.model_validate(payload)
