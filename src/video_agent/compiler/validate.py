"""Deterministic validator — the 'compiler authorizes' half of the pattern.

Given a Change Request and the Evidence Manifest it claims to edit, verify every
invariant from PLAN_02 §5 *before* any render is generated. The schema layer has
already guaranteed the op grammar is closed and no shell/path/command field can
appear; this layer enforces the semantic invariants (bounds, references, labels).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from video_agent.compiler.timecode import parse_timecode
from video_agent.schema import (
    BrollOp,
    CaptionOp,
    ChangeRequest,
    CropOp,
    CutOp,
    EvidenceManifest,
    JCutOp,
    LCutOp,
    PanOp,
    RemoveSegmentsOp,
    TransitionOp,
    TrimOp,
    ZoomOp,
)

# Sensitivity ordering: a CR may not claim a label exceeding its source's label.
_SENSITIVITY_ORDER = {"public": 0, "internal": 1, "confidential": 2, "secret": 3}


class CompileError(Exception):
    """Raised when a Change Request fails validation."""


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)


def _frame_dims(manifest: EvidenceManifest) -> tuple[int, int] | None:
    if manifest.tracks.video:
        v = manifest.tracks.video[0]
        return v.w, v.h
    return None


def _clip_duration(manifest: EvidenceManifest, clip_id: str) -> float | None:
    clip = manifest.clip(clip_id)
    if clip is None:
        return None
    return clip.end - clip.start


def validate_change_request(
    cr: ChangeRequest, manifest: EvidenceManifest
) -> ValidationResult:
    errors: list[str] = []
    clip_ids = manifest.clip_ids()

    # Sensitivity: CR label must be <= source label (§5).
    cr_level = _SENSITIVITY_ORDER.get(cr.sensitivity)
    src_level = _SENSITIVITY_ORDER.get(manifest.sensitivity)
    if cr_level is None:
        errors.append(f"unknown CR sensitivity label: {cr.sensitivity!r}")
    elif src_level is None:
        errors.append(f"unknown source sensitivity label: {manifest.sensitivity!r}")
    elif cr_level > src_level:
        errors.append(
            f"CR sensitivity {cr.sensitivity!r} exceeds source {manifest.sensitivity!r}"
        )

    for i, op in enumerate(cr.ops):
        prefix = f"op[{i}] {op.op}"

        # clip_id reference checks (any op that names a clip_id)
        clip_id = getattr(op, "clip_id", None)
        if clip_id is not None and clip_id not in clip_ids:
            errors.append(f"{prefix}: clip_id {clip_id!r} not found in manifest")

        if isinstance(op, CutOp):
            try:
                s_in = parse_timecode(op.source_in)
                s_out = parse_timecode(op.source_out)
            except ValueError as exc:
                errors.append(f"{prefix}: {exc}")
                continue
            if not s_in < s_out:
                errors.append(f"{prefix}: source_in must be < source_out")
            if s_out > manifest.duration_s + 1e-6:
                errors.append(f"{prefix}: source_out {s_out} exceeds duration")

        elif isinstance(op, TrimOp):
            if not op.in_ < op.out:
                errors.append(f"{prefix}: in ({op.in_}) must be < out ({op.out})")
            dur = _clip_duration(manifest, clip_id) if clip_id in clip_ids else None
            if dur is not None and op.out > dur + 1e-6:
                errors.append(f"{prefix}: out {op.out} exceeds clip duration {dur}")

        elif isinstance(op, RemoveSegmentsOp):
            dur = _clip_duration(manifest, clip_id) if clip_id in clip_ids else None
            for j, seg in enumerate(op.segments):
                if not seg.start < seg.end:
                    errors.append(f"{prefix}: segment[{j}] start must be < end")
                if dur is not None and seg.end > dur + 1e-6:
                    errors.append(f"{prefix}: segment[{j}] end {seg.end} exceeds clip duration {dur}")

        elif isinstance(op, CropOp):
            dims = _frame_dims(manifest)
            if dims is not None:
                w, h = dims
                b = op.box
                if b.x + b.w > w or b.y + b.h > h:
                    errors.append(
                        f"{prefix}: crop box exits frame ({b.x}+{b.w}x{b.y}+{b.h} vs {w}x{h})"
                    )

        elif isinstance(op, (ZoomOp, PanOp)):
            dur = _clip_duration(manifest, clip_id) if clip_id in clip_ids else None
            t0 = op.t if isinstance(op, ZoomOp) else 0.0
            if dur is not None and t0 + op.duration > dur + 1e-6:
                errors.append(f"{prefix}: window {t0}+{op.duration} exceeds clip duration {dur}")

        elif isinstance(op, CaptionOp):
            dur = _clip_duration(manifest, clip_id) if clip_id in clip_ids else None
            if op.duration is not None and dur is not None:
                if op.t + op.duration > dur + 1e-6:
                    errors.append(
                        f"{prefix}: caption window {op.t}+{op.duration} exceeds clip duration {dur}"
                    )

        elif isinstance(op, TransitionOp):
            if op.from_ not in clip_ids:
                errors.append(f"{prefix}: 'from' clip {op.from_!r} not found")
            if op.to not in clip_ids:
                errors.append(f"{prefix}: 'to' clip {op.to!r} not found")

        elif isinstance(op, BrollOp):
            if not op.query.strip():
                errors.append(f"{prefix}: broll query must be non-empty")

        elif isinstance(op, (JCutOp, LCutOp)):
            offset = op.lead_seconds if isinstance(op, JCutOp) else op.trail_seconds
            dur = _clip_duration(manifest, clip_id) if clip_id in clip_ids else None
            if dur is not None and offset > dur + 1e-6:
                errors.append(
                    f"{prefix}: offset {offset} exceeds clip duration {dur}"
                )

    return ValidationResult(ok=not errors, errors=errors)


def validate_or_raise(cr: ChangeRequest, manifest: EvidenceManifest) -> None:
    result = validate_change_request(cr, manifest)
    if not result.ok:
        raise CompileError("; ".join(result.errors))
