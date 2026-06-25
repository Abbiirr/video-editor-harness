"""Tests for the multi-clip timeline compiler (PLAN_02 §2.2 transition / §5.1)."""

import pytest

from video_agent.compiler import CompileError
from video_agent.compiler.timeline import (
    build_broll_command,
    build_timeline_command,
    compile_broll_overlay,
    compile_timeline,
    has_broll_overlay,
    is_multiclip,
)
from video_agent.schema import ChangeRequest, EvidenceManifest


def _two_clip_manifest(durA=3.0, durB=3.0, w=320, h=240):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=durA + durB,
        clips=[
            {"id": "c0", "source": "a.mp4", "start": 0.0, "end": durA},
            {"id": "c1", "source": "b.mp4", "start": 0.0, "end": durB},
        ],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
    )


def _transition_cr(ttype="xfade", duration=0.5):
    return ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "transition", "from": "c0", "to": "c1", "type": ttype, "duration": duration}],
    )


def test_is_multiclip_detects_transition():
    assert is_multiclip(_transition_cr()) is True
    assert is_multiclip(ChangeRequest(project_hash="sha256:abc", ops=[
        {"op": "trim", "clip_id": "c0", "in": 0.0, "out": 1.0}
    ])) is False


def test_transition_offset_is_first_clip_minus_duration():
    # durA=3, transition=0.5 → offset must be 2.5
    tr = compile_timeline(_transition_cr(duration=0.5), _two_clip_manifest(durA=3.0))
    assert "xfade=transition=fade:duration=0.5:offset=2.5" in tr.filter_complex
    assert "acrossfade=d=0.5" in tr.filter_complex


def test_transition_type_maps_to_xfade_preset():
    tr = compile_timeline(_transition_cr(ttype="dissolve"), _two_clip_manifest())
    assert "transition=dissolve" in tr.filter_complex


def test_build_timeline_command_has_two_inputs():
    argv = build_timeline_command(_transition_cr(), _two_clip_manifest(), ["a.mp4", "b.mp4"], "out.mp4")
    assert argv.count("-i") == 2
    assert "libx264" in argv
    assert argv[-1] == "out.mp4"


def test_broll_in_timeline_is_rejected_clearly():
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:01", "out": "00:00:03", "query": "city skyline"}],
    )
    with pytest.raises(CompileError) as exc:
        compile_timeline(cr, _two_clip_manifest())
    assert "broll" in str(exc.value).lower()


def test_codegen_is_deterministic():
    m = _two_clip_manifest()
    a = compile_timeline(_transition_cr(), m).filter_complex
    b = compile_timeline(_transition_cr(), m).filter_complex
    assert a == b


# --- chained N-clip transitions -------------------------------------------


def _three_clip_manifest(dur=3.0):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=dur * 3,
        clips=[
            {"id": "c0", "source": "a.mp4", "start": 0.0, "end": dur},
            {"id": "c1", "source": "b.mp4", "start": 0.0, "end": dur},
            {"id": "c2", "source": "c.mp4", "start": 0.0, "end": dur},
        ],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": 320, "h": 240, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
    )


def _chain_cr(d=0.5):
    return ChangeRequest(
        project_hash="sha256:abc",
        ops=[
            {"op": "transition", "from": "c0", "to": "c1", "type": "xfade", "duration": d},
            {"op": "transition", "from": "c1", "to": "c2", "type": "xfade", "duration": d},
        ],
    )


def test_chained_transition_cumulative_offsets():
    tr = compile_timeline(_chain_cr(d=0.5), _three_clip_manifest(dur=3.0))
    fc = tr.filter_complex
    # offset_0 = 3 - 0.5 = 2.5 ; offset_1 = 5.5 - 0.5 = 5.0
    assert "offset=2.5" in fc
    assert "offset=5.0" in fc
    assert fc.count("xfade=") == 2
    assert fc.count("acrossfade=") == 2
    assert tr.inputs == ["a.mp4", "b.mp4", "c.mp4"]
    assert "[vout]" in fc and "[aout]" in fc


def test_make_me_a_trailer_chains_all_clips():
    from video_agent.compiler import validate_change_request
    from video_agent.templates import make_me_a_trailer

    m = _three_clip_manifest()
    cr = make_me_a_trailer(m, duration=0.4)
    trs = [o for o in cr.ops if o.op == "transition"]
    assert len(trs) == 2  # n-1 transitions for n clips
    assert trs[0].from_ == "c0" and trs[0].to == "c1"
    assert trs[1].from_ == "c1" and trs[1].to == "c2"
    assert validate_change_request(cr, m).ok
    # The trailer CR compiles to a real chained timeline.
    assert compile_timeline(cr, m).filter_complex.count("xfade=") == 2


def test_chain_must_be_connected():
    # c0->c1 then c2->c3 is not a connected path
    m = _three_clip_manifest()
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[
            {"op": "transition", "from": "c0", "to": "c1", "type": "xfade", "duration": 0.5},
            {"op": "transition", "from": "c2", "to": "c0", "type": "xfade", "duration": 0.5},
        ],
    )
    with pytest.raises(CompileError):
        compile_timeline(cr, m)


# --- broll overlay path (broll with a local source) -----------------------


def _broll_manifest(dur=10.0, w=320, h=240):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=dur,
        clips=[{"id": "c0", "source": "base.mp4", "start": 0.0, "end": dur}],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
    )


def test_broll_with_source_is_detected_as_overlay():
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:02", "out": "00:00:04",
              "query": "city", "source": "assets/broll.mp4"}],
    )
    assert has_broll_overlay(cr) is True
    # A source-less broll is NOT an overlay (it stays a parse-only stub).
    parse_only = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:02", "out": "00:00:04", "query": "city"}],
    )
    assert has_broll_overlay(parse_only) is False


def test_broll_overlay_compiles_to_enabled_overlay():
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:02", "out": "00:00:04",
              "query": "city", "source": "assets/broll.mp4"}],
    )
    tr = compile_broll_overlay(cr, _broll_manifest())
    fc = tr.filter_complex
    assert "overlay=enable='between(t,2.0,4.0)'" in fc
    assert "[vout]" in fc
    assert tr.inputs == ["base.mp4", "assets/broll.mp4"]


def test_broll_overlay_command_has_base_plus_asset_inputs():
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:01", "out": "00:00:03",
              "query": "skyline", "source": "assets/broll.mp4"}],
    )
    argv = build_broll_command(cr, _broll_manifest(), "out.mp4", sources=["/real/base.mp4", "assets/broll.mp4"])
    assert argv.count("-i") == 2
    assert "/real/base.mp4" in argv  # base source resolved to its real path
    assert "assets/broll.mp4" in argv
    assert "libx264" in argv
    assert argv[-1] == "out.mp4"


def test_broll_overlay_is_deterministic():
    cr = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:02", "out": "00:00:04",
              "query": "city", "source": "assets/broll.mp4"}],
    )
    m = _broll_manifest()
    assert compile_broll_overlay(cr, m).filter_complex == compile_broll_overlay(cr, m).filter_complex
