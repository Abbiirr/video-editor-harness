"""Multi-clip timeline compiler — cross-clip transitions (PLAN_02 §2.2 / §5.1).

The single-source backend (``ffmpeg_backend``) folds ops over one input. A
``transition`` op joins two *different* clips, which needs a multi-input
filtergraph: each clip is normalised (timebase/fps/format/scale) and joined with
``xfade`` (video) + ``acrossfade`` (audio). The xfade ``offset`` is the first
clip's duration minus the transition duration.

MVP scope: a single transition between exactly two clips. Longer chains and
``broll`` (which needs a stock/asset resolver) are rejected with a clear message
rather than mis-rendered.
"""

from __future__ import annotations

from dataclasses import dataclass

from video_agent.compiler.ffmpeg_backend import _num
from video_agent.compiler.timecode import parse_timecode
from video_agent.compiler.validate import CompileError
from video_agent.schema import BrollOp, ChangeRequest, EvidenceManifest, TransitionOp

# PLAN_02 transition vocabulary → ffmpeg xfade presets.
_XFADE_PRESETS = {
    "xfade": "fade",
    "fade": "fade",
    "dissolve": "dissolve",
    "wipe": "wipeleft",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
    "slide": "slideleft",
    "dip": "fadeblack",
    "dip-to-color": "fadeblack",
    "dipto": "fadeblack",
}

_MULTICLIP_OPS = {"transition"}


def is_multiclip(cr: ChangeRequest) -> bool:
    return any(op.op in _MULTICLIP_OPS for op in cr.ops)


def _broll_with_source(cr: ChangeRequest) -> list[BrollOp]:
    """The broll ops that carry a local asset path (renderable as an overlay)."""

    return [op for op in cr.ops if isinstance(op, BrollOp) and op.source]


def has_broll_overlay(cr: ChangeRequest) -> bool:
    return bool(_broll_with_source(cr))


@dataclass
class TimelineRender:
    inputs: list[str]
    filter_complex: str
    video_label: str
    audio_label: str
    has_audio: bool


def _ordered_chain(cr: ChangeRequest, manifest: EvidenceManifest) -> tuple[list, list[TransitionOp]]:
    """Resolve the connected clip path c0 -> c1 -> ... from the transition ops.

    The transitions must form a single path: each transition's ``from`` equals the
    previous transition's ``to``.
    """

    transitions = [op for op in cr.ops if isinstance(op, TransitionOp)]
    if not transitions:
        raise CompileError("timeline needs at least one transition")

    clip_ids: list[str] = [transitions[0].from_]
    for i, tr in enumerate(transitions):
        if tr.from_ != clip_ids[-1]:
            raise CompileError(
                f"transitions must form a connected chain; transition[{i}] from "
                f"{tr.from_!r} does not continue {clip_ids[-1]!r}"
            )
        clip_ids.append(tr.to)

    clips = []
    for cid in clip_ids:
        clip = manifest.clip(cid)
        if clip is None:
            raise CompileError(f"transition references unknown clip {cid!r}")
        clips.append(clip)
    return clips, transitions


def compile_timeline(cr: ChangeRequest, manifest: EvidenceManifest) -> TimelineRender:
    for op in cr.ops:
        if op.op == "broll":
            raise CompileError(
                "op 'broll' needs a stock/asset resolver; not renderable by the "
                "timeline compiler"
            )

    clips, transitions = _ordered_chain(cr, manifest)

    has_audio = bool(manifest.tracks.audio)
    if manifest.tracks.video:
        v = manifest.tracks.video[0]
        w, h, fps = v.w, v.h, v.fps
    else:
        w, h, fps = 1280, 720, 30.0
    fps_i = int(round(fps)) or 30

    chains: list[str] = []
    # Normalise each input so xfade gets matching timebase/fps/format/size.
    for i, clip in enumerate(clips):
        trim = ""
        if clip.start > 0.0:  # a real sub-window of its source
            trim = f"trim=start={_num(clip.start)}:end={_num(clip.end)},setpts=PTS-STARTPTS,"
        chains.append(
            f"[{i}:v]{trim}settb=AVTB,fps={fps_i},format=yuv420p,scale={w}:{h}[v{i}]"
        )

    # Chain the xfades with cumulative offsets.
    running = clips[0].end - clips[0].start
    prev_v = "[v0]"
    for i, tr in enumerate(transitions):
        d = tr.duration
        offset = max(0.0, running - d)
        preset = _XFADE_PRESETS.get(tr.type, "fade")
        out_v = "[vout]" if i == len(transitions) - 1 else f"[vx{i + 1}]"
        chains.append(
            f"{prev_v}[v{i + 1}]xfade=transition={preset}:duration={_num(d)}:offset={_num(offset)}{out_v}"
        )
        prev_v = out_v
        running = running + (clips[i + 1].end - clips[i + 1].start) - d

    if has_audio:
        prev_a = "[0:a]"
        for i, tr in enumerate(transitions):
            out_a = "[aout]" if i == len(transitions) - 1 else f"[ax{i + 1}]"
            chains.append(f"{prev_a}[{i + 1}:a]acrossfade=d={_num(tr.duration)}{out_a}")
            prev_a = out_a

    return TimelineRender(
        inputs=[clip.source for clip in clips],
        filter_complex=";".join(chains),
        video_label="[vout]",
        audio_label="[aout]",
        has_audio=has_audio,
    )


def build_timeline_command(
    cr: ChangeRequest,
    manifest: EvidenceManifest,
    sources: list[str],
    out: str,
    *,
    crf: int = 18,
    preset: str = "medium",
) -> list[str]:
    """Full deterministic ffmpeg argv for a two-clip transition.

    ``sources`` maps the timeline's input slots (the order from
    ``TimelineRender.inputs``) to real file paths.
    """

    tr = compile_timeline(cr, manifest)
    # Map the logical sources to provided paths by position.
    path_for = dict(zip(tr.inputs, sources)) if len(sources) == len(tr.inputs) else {}
    argv = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-fflags", "+bitexact"]
    for logical in tr.inputs:
        argv += ["-i", path_for.get(logical, logical)]
    argv += ["-filter_complex", tr.filter_complex, "-map", tr.video_label]
    if tr.has_audio:
        argv += ["-map", tr.audio_label, "-c:a", "aac", "-b:a", "128k"]
    argv += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-flags", "+bitexact", "-fflags", "+bitexact", "-map_metadata", "-1", "-bitexact",
        out,
    ]
    return argv


def compile_broll_overlay(cr: ChangeRequest, manifest: EvidenceManifest) -> TimelineRender:
    """Render ``broll`` ops (with a local ``source``) as top-layer overlays.

    Input 0 is the base source; each broll asset is an extra input scaled to the
    base frame and overlaid for its ``[in, out]`` window via ``enable=between``.
    Multiple broll ops stack in order. This is the asset-resolved render path the
    single-source backend deliberately rejects.
    """

    brolls = _broll_with_source(cr)
    if not brolls:
        raise CompileError("compile_broll_overlay needs at least one broll op with a source")

    if manifest.tracks.video:
        v = manifest.tracks.video[0]
        w, h, fps = v.w, v.h, v.fps
    else:
        w, h, fps = 1280, 720, 30.0
    fps_i = int(round(fps)) or 30
    has_audio = bool(manifest.tracks.audio)

    inputs: list[str] = [manifest.clips[0].source if manifest.clips else "0"]
    chains: list[str] = [f"[0:v]settb=AVTB,fps={fps_i},format=yuv420p,scale={w}:{h}[base0]"]
    prev = "[base0]"
    for i, op in enumerate(brolls):
        assert op.source is not None  # _broll_with_source filters on this
        inputs.append(op.source)
        idx = i + 1  # input slot for this asset
        t0, t1 = parse_timecode(op.in_), parse_timecode(op.out)
        chains.append(
            f"[{idx}:v]settb=AVTB,fps={fps_i},format=yuv420p,scale={w}:{h}[bv{idx}]"
        )
        out_v = "[vout]" if i == len(brolls) - 1 else f"[ov{idx}]"
        chains.append(
            f"{prev}[bv{idx}]overlay=enable='between(t,{_num(t0)},{_num(t1)})'{out_v}"
        )
        prev = out_v

    if has_audio:
        chains.append("[0:a]anull[aout]")

    return TimelineRender(
        inputs=inputs,
        filter_complex=";".join(chains),
        video_label="[vout]",
        audio_label="[aout]",
        has_audio=has_audio,
    )


def build_broll_command(
    cr: ChangeRequest,
    manifest: EvidenceManifest,
    out: str,
    *,
    sources: list[str] | None = None,
    crf: int = 18,
    preset: str = "medium",
) -> list[str]:
    """Full deterministic ffmpeg argv for a base source + broll overlays.

    ``sources`` (if given) maps the logical input slots — the order from
    ``TimelineRender.inputs`` — to real file paths (e.g. the base clip's
    basename resolved to its on-disk path).
    """

    tr = compile_broll_overlay(cr, manifest)
    path_for = dict(zip(tr.inputs, sources)) if sources and len(sources) == len(tr.inputs) else {}
    argv = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-fflags", "+bitexact"]
    for logical in tr.inputs:
        argv += ["-i", path_for.get(logical, logical)]
    argv += ["-filter_complex", tr.filter_complex, "-map", tr.video_label]
    if tr.has_audio:
        argv += ["-map", tr.audio_label, "-c:a", "aac", "-b:a", "128k"]
    argv += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-flags", "+bitexact", "-fflags", "+bitexact", "-map_metadata", "-1", "-bitexact",
        out,
    ]
    return argv
