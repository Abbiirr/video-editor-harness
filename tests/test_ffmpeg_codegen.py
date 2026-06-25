"""Tests for FFmpeg filtergraph code generation (PLAN_02 §4 / §5.4).

These are pure string-level tests: the compiler turns a validated CR into a
deterministic ``filter_complex`` and a full ffmpeg argv. No ffmpeg is invoked
here (that is the e2e render test); these lock down the codegen itself.
"""

import pytest

from video_agent.compiler import CompileError
from video_agent.compiler.ffmpeg_backend import (
    build_ffmpeg_command,
    chapters_ffmetadata,
    compile_filtergraph,
    escape_drawtext,
)
from video_agent.schema import ChangeRequest, EvidenceManifest


def _manifest(duration=30.0, w=1280, h=720):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": duration}],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
    )


def _cr(ops):
    return ChangeRequest(version="1.0", project_hash="sha256:abc", ops=ops)


def test_escape_drawtext_handles_specials():
    out = escape_drawtext("Q3 revenue: 12% \\ 'up'")
    assert ":" not in out.replace("\\:", "")  # every colon is escaped
    assert "\\%" in out
    assert "\\'" in out


def test_trim_compiles_to_trim_and_atrim():
    fg = compile_filtergraph(_cr([{"op": "trim", "clip_id": "c0", "in": 1.0, "out": 5.0}]), _manifest())
    assert "trim=start=1.0:end=5.0" in fg.filter_complex
    assert "atrim=start=1.0:end=5.0" in fg.filter_complex
    assert "setpts=PTS-STARTPTS" in fg.filter_complex


def test_caption_compiles_to_drawtext_with_enable_window():
    fg = compile_filtergraph(
        _cr([{"op": "caption", "clip_id": "c0", "text": "Hello: world", "t": 1.0, "duration": 2.0}]),
        _manifest(),
    )
    assert "drawtext=" in fg.filter_complex
    assert "enable=" in fg.filter_complex
    assert "between(t,1.0,3.0)" in fg.filter_complex


def test_word_by_word_caption_renders_progressive_drawtext():
    fg = compile_filtergraph(
        _cr([{
            "op": "caption", "clip_id": "c0", "text": "Hello world now",
            "style": "word-by-word", "t": 0.0, "duration": 3.0,
            "words": [{"t": 0.0, "w": "Hello"}, {"t": 1.0, "w": "world"}, {"t": 2.0, "w": "now"}],
        }]),
        _manifest(),
    )
    fc = fg.filter_complex
    assert fc.count("drawtext=") == 3  # one per word (progressive reveal)
    assert "between(t,0.0,1.0)" in fc
    assert "between(t,1.0,2.0)" in fc
    assert "between(t,2.0,3.0)" in fc
    assert "Hello world now" in fc  # last layer shows the full cumulative line


def test_static_caption_is_single_drawtext():
    fg = compile_filtergraph(
        _cr([{"op": "caption", "clip_id": "c0", "text": "hi", "t": 0.0, "duration": 1.0}]),
        _manifest(),
    )
    assert fg.filter_complex.count("drawtext=") == 1


def test_normalize_audio_compiles_to_loudnorm():
    fg = compile_filtergraph(_cr([{"op": "normalize_audio", "target_lufs": -16.0}]), _manifest())
    assert "loudnorm=I=-16.0" in fg.filter_complex


def test_speed_compiles_to_setpts_and_atempo():
    fg = compile_filtergraph(_cr([{"op": "speed", "clip_id": "c0", "rate": 1.5}]), _manifest())
    assert "setpts=PTS/1.5" in fg.filter_complex or "setpts=0.6667*PTS" in fg.filter_complex
    assert "atempo=1.5" in fg.filter_complex


def test_color_named_lut_compiles_to_eq():
    fg = compile_filtergraph(_cr([{"op": "color", "clip_id": "c0", "lut": "warm_indoor"}]), _manifest())
    assert "eq=" in fg.filter_complex or "colortemperature=" in fg.filter_complex


def test_zoom_codegen_pins_output_size_to_source():
    # Regression: zoompan defaults to 1280x720 unless s= is set — must keep source size.
    fg = compile_filtergraph(
        _cr([{"op": "zoom", "clip_id": "c0", "scale": 1.5, "t": 0.0, "duration": 3.0}]),
        _manifest(w=320, h=240),
    )
    assert "zoompan=" in fg.filter_complex
    assert "s=320x240" in fg.filter_complex


def test_crop_compiles_to_crop_filter():
    fg = compile_filtergraph(
        _cr([{"op": "crop", "clip_id": "c0", "box": {"x": 100, "y": 50, "w": 640, "h": 360}}]),
        _manifest(),
    )
    assert "crop=640:360:100:50" in fg.filter_complex


def test_remove_segments_compiles_to_select_and_aselect():
    fg = compile_filtergraph(
        _cr([{"op": "remove_segments", "clip_id": "c0",
              "segments": [{"start": 2.0, "end": 4.0}, {"start": 10.0, "end": 11.0}]}]),
        _manifest(),
    )
    assert "select='not(between(t,2.0,4.0))*not(between(t,10.0,11.0))'" in fg.filter_complex
    assert "setpts=N/FRAME_RATE/TB" in fg.filter_complex
    assert "aselect=" in fg.filter_complex
    assert "asetpts=N/SR/TB" in fg.filter_complex


def test_remove_segments_empty_is_noop():
    fg = compile_filtergraph(
        _cr([{"op": "remove_segments", "clip_id": "c0", "segments": []}]), _manifest()
    )
    assert "select=" not in fg.filter_complex


def test_filtergraph_codegen_is_deterministic():
    cr = _cr(
        [
            {"op": "trim", "clip_id": "c0", "in": 0.0, "out": 5.0},
            {"op": "caption", "clip_id": "c0", "text": "x", "t": 0.0, "duration": 1.0},
            {"op": "normalize_audio", "target_lufs": -16.0},
        ]
    )
    a = compile_filtergraph(cr, _manifest()).filter_complex
    b = compile_filtergraph(cr, _manifest()).filter_complex
    assert a == b


def test_build_ffmpeg_command_is_bitexact_and_pinned():
    cr = _cr([{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 5.0}])
    argv = build_ffmpeg_command(cr, _manifest(), "in.mp4", "out.mp4")
    assert argv[0] == "ffmpeg"
    assert "-filter_complex" in argv
    assert "libx264" in argv
    # Deterministic: bitexact + stripped metadata
    assert "-bitexact" in argv or "+bitexact" in " ".join(argv)
    assert argv[-1] == "out.mp4"


def test_chapters_ffmetadata_generates_chapters():
    cr = _cr([
        {"op": "chapter", "t": 0.0, "title": "Intro"},
        {"op": "chapter", "t": 3.0, "title": "Main"},
    ])
    meta = chapters_ffmetadata(cr, total_duration=6.0)
    assert meta is not None
    assert ";FFMETADATA1" in meta
    assert "title=Intro" in meta and "title=Main" in meta
    assert "START=0" in meta and "START=3000" in meta
    assert "END=3000" in meta and "END=6000" in meta


def test_chapters_ffmetadata_none_without_chapter_ops():
    assert chapters_ffmetadata(_cr([{"op": "normalize_audio", "target_lufs": -16.0}]), 6.0) is None


def test_chapters_ffmetadata_escapes_special_chars():
    cr = _cr([{"op": "chapter", "t": 0.0, "title": "Q3=up; #1"}])
    meta = chapters_ffmetadata(cr, total_duration=6.0)
    assert "\\=" in meta and "\\;" in meta and "\\#" in meta


def test_build_command_with_chapters_maps_chapters_and_keeps_titles():
    cr = _cr([{"op": "chapter", "t": 0.0, "title": "Intro"}])
    argv = build_ffmpeg_command(cr, _manifest(), "in.mp4", "out.mp4", chapters_meta_path="/tmp/m.txt")
    assert "-map_chapters" in argv
    assert "/tmp/m.txt" in argv
    assert "-map_metadata" not in argv  # don't strip metadata, else titles vanish


def test_transition_op_rejected_by_single_source_backend():
    cr = _cr([{"op": "transition", "from": "c0", "to": "c0", "type": "xfade", "duration": 0.4}])
    with pytest.raises(CompileError):
        compile_filtergraph(cr, _manifest())


# --- music_duck (sidechaincompress) --------------------------------------


def test_music_duck_compiles_to_sidechaincompress_keyed_on_voice():
    fg = compile_filtergraph(
        _cr([{"op": "music_duck", "track": "music", "below": "voice", "ratio_db": -12.0}]),
        _manifest(),
    )
    fc = fg.filter_complex
    assert "sidechaincompress=" in fc
    # The compressor is keyed on the voice branch and ducks the music branch.
    assert "voice_voice" in fc and "music_music" in fc
    assert "ratio=12.0" in fc  # |ratio_db| → compressor ratio
    assert fc.rstrip().endswith("[aout]")


def test_music_duck_without_audio_is_noop():
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=10.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 10.0}],
        tracks={"video": [{"stream": 0, "codec": "h264", "w": 320, "h": 240, "fps": 30}]},
    )
    fg = compile_filtergraph(
        _cr([{"op": "music_duck", "track": "music", "below": "voice", "ratio_db": -12.0}]), m
    )
    assert "sidechaincompress" not in fg.filter_complex
    assert fg.has_audio is False


# --- J/L cuts (adelay) ----------------------------------------------------


def test_jcut_compiles_to_adelay():
    fg = compile_filtergraph(
        _cr([{"op": "jcut", "clip_id": "c0", "lead_seconds": 1.5}]), _manifest()
    )
    assert "adelay=1500:all=1" in fg.filter_complex


def test_lcut_compiles_to_adelay():
    fg = compile_filtergraph(
        _cr([{"op": "lcut", "clip_id": "c0", "trail_seconds": 0.75}]), _manifest()
    )
    assert "adelay=750:all=1" in fg.filter_complex


def test_jcut_without_audio_is_noop():
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=10.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 10.0}],
        tracks={"video": [{"stream": 0, "codec": "h264", "w": 320, "h": 240, "fps": 30}]},
    )
    fg = compile_filtergraph(_cr([{"op": "jcut", "clip_id": "c0", "lead_seconds": 1.0}]), m)
    assert "adelay" not in fg.filter_complex
