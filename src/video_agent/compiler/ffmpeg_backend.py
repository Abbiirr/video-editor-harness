"""FFmpeg backend — compile a validated Change Request to a deterministic render.

This is the single-source MVP backend (PLAN_02 §4.1: FFmpeg is the default; the
99% structural path). Ops fold sequentially over one source's video and audio
chains. Multi-clip ops (``transition``, ``broll``) need a multi-input timeline
and are explicitly rejected here rather than silently dropped.

Determinism (PLAN_02 §8.2): the encoder, pixel format, and timebase are pinned,
metadata is stripped, and ``-bitexact`` is set, so re-rendering the same CR over
the same source yields frame-identical output.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from video_agent.compiler.timecode import parse_timecode
from video_agent.compiler.validate import CompileError
from video_agent.schema import (
    CalloutOp,
    CaptionOp,
    ChangeRequest,
    ChapterOp,
    ColorOp,
    CropOp,
    CutOp,
    EvidenceManifest,
    JCutOp,
    LCutOp,
    MusicDuckOp,
    NormalizeAudioOp,
    OverlayOp,
    PanOp,
    RemoveSegmentsOp,
    SpeedOp,
    TrimOp,
    ZoomOp,
)

# A widely-available font so drawtext renders without fontconfig surprises.
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/Library/Fonts/Arial.ttf",
]

# Named LUTs (PLAN_02 §2.2 `color`) → deterministic eq parameters.
_NAMED_LUTS = {
    "warm_indoor": "eq=gamma_r=1.06:gamma_b=0.94:saturation=1.05",
    "cool_outdoor": "eq=gamma_b=1.06:gamma_r=0.96:saturation=1.02",
    "neutral": "eq=contrast=1.0",
    "punchy": "eq=contrast=1.12:saturation=1.15",
    "bw": "hue=s=0",
}

# Multi-clip / external-asset ops the single-source backend cannot render.
_MULTI_SOURCE_OPS = {"transition", "broll"}
# Ops handled outside the AV filtergraph (metadata only) — skipped by the graph.
_METADATA_OPS = {"chapter"}


def default_font() -> str | None:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


DEFAULT_FONT = default_font()


def escape_drawtext(text: str) -> str:
    """Escape text for an inline ffmpeg drawtext ``text='...'`` value."""

    out = text.replace("\\", "\\\\")
    out = out.replace(":", "\\:")
    out = out.replace("'", "\\'")
    out = out.replace("%", "\\%")
    out = out.replace("\n", "\\n")
    return out


def _drawtext(text: str, t0: float, t1: float | None, font: str | None) -> str:
    """One bottom-centered drawtext filter, optionally time-gated."""

    parts = [
        f"text='{escape_drawtext(text)}'",
        "fontcolor=white",
        "fontsize=36",
        "box=1",
        "boxcolor=black@0.5",
        "boxborderw=10",
        "x=(w-text_w)/2",
        "y=h-text_h-40",
    ]
    if font:
        parts.append(f"fontfile={font}")
    if t1 is not None:
        parts.append(f"enable='between(t,{_num(t0)},{_num(t1)})'")
    return "drawtext=" + ":".join(parts)


def _escape_ffmetadata(text: str) -> str:
    out = text
    for ch in ("\\", "=", ";", "#"):
        out = out.replace(ch, "\\" + ch)
    return out.replace("\n", " ")


def chapters_ffmetadata(cr: ChangeRequest, total_duration: float) -> str | None:
    """Build an FFMETADATA chapter block, or None if the CR has no chapter ops.

    Chapter times are in the OUTPUT timeline. Each chapter ends where the next
    begins; the last ends at ``total_duration`` (ffmpeg does not clamp, so the
    caller passes the project's duration).
    """

    chapters = sorted((op for op in cr.ops if isinstance(op, ChapterOp)), key=lambda c: c.t)
    if not chapters:
        return None
    lines = [";FFMETADATA1"]
    for i, ch in enumerate(chapters):
        start_ms = int(round(ch.t * 1000))
        if i + 1 < len(chapters):
            end_ms = int(round(chapters[i + 1].t * 1000))
        else:
            end_ms = int(round(max(total_duration, ch.t + 0.001) * 1000))
        end_ms = max(end_ms, start_ms + 1)
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={_escape_ffmetadata(ch.title)}",
        ]
    return "\n".join(lines) + "\n"


@dataclass
class FilterGraph:
    filter_complex: str
    video_label: str
    audio_label: str
    has_audio: bool


def _atempo_chain(rate: float) -> str:
    """atempo accepts 0.5..2.0; decompose larger/smaller rates into a chain."""

    factors: list[float] = []
    remaining = rate
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={_num(f)}" for f in factors)


def _num(x: float) -> str:
    """Format a float deterministically, always keeping at least one decimal.

    1.0 -> "1.0", 1.5 -> "1.5", -16.0 -> "-16.0". Stable across runs (no float
    noise), which matters because the filtergraph string is content-addressed.
    """

    s = f"{x:.6f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def compile_filtergraph(cr: ChangeRequest, manifest: EvidenceManifest, *, font: str | None = None) -> FilterGraph:
    font = font if font is not None else DEFAULT_FONT
    has_audio = bool(manifest.tracks.audio)
    if manifest.tracks.video:
        v0 = manifest.tracks.video[0]
        src_w, src_h, src_fps = v0.w, v0.h, int(round(v0.fps)) or 30
    else:
        src_w, src_h, src_fps = 0, 0, 30

    v_filters: list[str] = []
    a_filters: list[str] = []

    for op in cr.ops:
        kind = op.op
        if kind in _MULTI_SOURCE_OPS:
            raise CompileError(
                f"op {kind!r} requires a multi-clip timeline; not supported by the "
                f"single-source FFmpeg backend"
            )
        if kind in _METADATA_OPS:
            continue

        if isinstance(op, (TrimOp, CutOp)):
            if isinstance(op, TrimOp):
                s_in, s_out = op.in_, op.out
            else:
                s_in, s_out = parse_timecode(op.source_in), parse_timecode(op.source_out)
            v_filters.append(f"trim=start={_num(s_in)}:end={_num(s_out)}")
            v_filters.append("setpts=PTS-STARTPTS")
            if has_audio:
                a_filters.append(f"atrim=start={_num(s_in)}:end={_num(s_out)}")
                a_filters.append("asetpts=PTS-STARTPTS")

        elif isinstance(op, RemoveSegmentsOp):
            if op.segments:
                keep = "*".join(
                    f"not(between(t,{_num(s.start)},{_num(s.end)}))" for s in op.segments
                )
                v_filters.append(f"select='{keep}'")
                v_filters.append("setpts=N/FRAME_RATE/TB")
                if has_audio:
                    a_filters.append(f"aselect='{keep}'")
                    a_filters.append("asetpts=N/SR/TB")

        elif isinstance(op, SpeedOp):
            v_filters.append(f"setpts=PTS/{_num(op.rate)}")
            if has_audio:
                a_filters.append(_atempo_chain(op.rate))

        elif isinstance(op, CropOp):
            b = op.box
            v_filters.append(f"crop={b.w}:{b.h}:{b.x}:{b.y}")

        elif isinstance(op, ColorOp):
            v_filters.append(_NAMED_LUTS.get(op.lut, "eq=contrast=1.0"))

        elif isinstance(op, CaptionOp):
            if op.style == "word-by-word" and op.words:
                # Progressive reveal: word i shows the cumulative line during its window.
                words = sorted(op.words, key=lambda w: w.t)
                end_t = op.t + op.duration if op.duration is not None else words[-1].t + 2.0
                for i, wd in enumerate(words):
                    wt1 = words[i + 1].t if i + 1 < len(words) else end_t
                    cumulative = " ".join(w.w for w in words[: i + 1])
                    v_filters.append(_drawtext(cumulative, wd.t, wt1, font))
            else:
                t1 = op.t + op.duration if op.duration is not None else None
                v_filters.append(_drawtext(op.text, op.t, t1, font))

        elif isinstance(op, OverlayOp):
            # Lower-third bar as a deterministic drawbox (no external asset needed).
            v_filters.append("drawbox=x=0:y=ih-120:w=iw:h=120:color=black@0.4:t=fill")

        elif isinstance(op, (ZoomOp, PanOp)):
            to_scale = op.to_scale if isinstance(op, PanOp) else op.scale
            # zoompan defaults its output to 1280x720 unless s= is pinned, which
            # would silently rescale the video — pin it to the source size + fps.
            size = f":s={src_w}x{src_h}:fps={src_fps}" if src_w and src_h else ""
            v_filters.append(
                f"zoompan=z='min(zoom+0.0015,{_num(float(to_scale))})':d=1:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'{size}"
            )

        elif isinstance(op, NormalizeAudioOp):
            if has_audio:
                a_filters.append(f"loudnorm=I={_num(op.target_lufs)}:TP=-1.5:LRA=11")

        elif isinstance(op, CalloutOp):
            v_filters.append("drawbox=x=iw/2-80:y=ih/2-80:w=160:h=160:color=yellow:t=4")

        elif isinstance(op, (JCutOp, LCutOp)):
            # J/L cut: shift the audio relative to the picture with adelay. A
            # J-cut leads the audio in early; an L-cut trails it out late. The
            # single-source backend has one audio stream, so this delays it as a
            # whole — the agreed MVP ceiling.
            if has_audio:
                seconds = op.lead_seconds if isinstance(op, JCutOp) else op.trail_seconds
                delay_ms = int(round(seconds * 1000))
                a_filters.append(f"adelay={delay_ms}:all=1")

        # music_duck/chapter handled below or as metadata; no in-loop filter.

    # Always finish the video chain with a deterministic pixel format.
    v_filters.append("format=yuv420p")

    chains: list[str] = []
    v_chain = ",".join(v_filters)
    chains.append(f"[0:v]{v_chain}[vout]")
    if has_audio:
        a_chain = ",".join(a_filters) if a_filters else "anull"
        duck = _music_duck_chain(cr, a_chain)
        chains.append(duck if duck is not None else f"[0:a]{a_chain}[aout]")

    return FilterGraph(
        filter_complex=";".join(chains),
        video_label="[vout]",
        audio_label="[aout]",
        has_audio=has_audio,
    )


def _music_duck_chain(cr: ChangeRequest, a_chain: str) -> str | None:
    """Build the audio sub-chain for a ``music_duck`` op, or None if absent.

    ``sidechaincompress`` keys the music's gain on a second (voice) input. The
    single-source backend has one audio stream, so the prior chain output is
    split: one branch is the music to be ducked, the other is the voice key.
    ``ratio_db`` (e.g. -12) maps to the compressor ratio that attenuates the
    music while the voice is present.
    """

    duck = next((op for op in cr.ops if isinstance(op, MusicDuckOp)), None)
    if duck is None:
        return None
    # |ratio_db| dB of attenuation → a compressor ratio (clamped to a sane band).
    ratio = max(1.0, min(20.0, abs(duck.ratio_db)))
    return (
        f"[0:a]{a_chain},asplit=2[music_{_san(duck.track)}][voice_{_san(duck.below)}];"
        f"[music_{_san(duck.track)}][voice_{_san(duck.below)}]"
        f"sidechaincompress=threshold=0.05:ratio={_num(ratio)}:attack=20:release=250[aout]"
    )


def _san(name: str) -> str:
    """Sanitise a track name into a safe filtergraph label fragment."""

    return "".join(c if c.isalnum() else "_" for c in name) or "x"


def build_ffmpeg_command(
    cr: ChangeRequest,
    manifest: EvidenceManifest,
    src: str,
    out: str,
    *,
    font: str | None = None,
    crf: int = 18,
    preset: str = "medium",
    chapters_meta_path: str | None = None,
) -> list[str]:
    """Build the full, deterministic ffmpeg argv for a validated CR."""

    fg = compile_filtergraph(cr, manifest, font=font)
    argv = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-fflags", "+bitexact", "-i", src]
    if chapters_meta_path is not None:
        argv += ["-i", chapters_meta_path]
    argv += ["-filter_complex", fg.filter_complex, "-map", fg.video_label]
    if fg.has_audio:
        argv += ["-map", fg.audio_label, "-c:a", "aac", "-b:a", "128k"]
    argv += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-flags", "+bitexact", "-fflags", "+bitexact", "-bitexact",
    ]
    if chapters_meta_path is not None:
        # Pull chapters from the metadata input; keep its tags (don't strip metadata).
        argv += ["-map_chapters", "1"]
    else:
        argv += ["-map_metadata", "-1"]
    argv.append(out)
    return argv
