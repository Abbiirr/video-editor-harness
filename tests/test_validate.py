"""Tests for the deterministic compiler validator (PLAN_02 §5).

'Agent proposes, compiler authorizes.' The validator is a non-LLM gate that
rejects malformed or out-of-bounds Change Requests before anything renders.
"""

import pytest

from video_agent.compiler import (
    CompileError,
    parse_timecode,
    validate_change_request,
)
from video_agent.schema import ChangeRequest, EvidenceManifest


def _manifest(duration=120.0, w=1920, h=1080, sensitivity="internal"):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        sensitivity=sensitivity,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": duration}],
        tracks={"video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}]},
    )


def _cr(ops, sensitivity="internal"):
    return ChangeRequest(
        version="1.0", project_hash="sha256:abc", sensitivity=sensitivity, ops=ops
    )


# --- timecode parsing -----------------------------------------------------


def test_parse_timecode_hms():
    assert parse_timecode("00:01:12.40") == pytest.approx(72.40)
    assert parse_timecode("01:00") == pytest.approx(60.0)
    assert parse_timecode("3.5") == pytest.approx(3.5)


# --- valid case -----------------------------------------------------------


def test_valid_cr_passes():
    cr = _cr([{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 10.0}])
    result = validate_change_request(cr, _manifest())
    assert result.ok, result.errors


# --- invariants -----------------------------------------------------------


def test_trim_out_beyond_duration_rejected():
    cr = _cr([{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 999.0}])
    result = validate_change_request(cr, _manifest(duration=120.0))
    assert not result.ok
    assert any("duration" in e.lower() or "out" in e.lower() for e in result.errors)


def test_trim_in_not_less_than_out_rejected():
    cr = _cr([{"op": "trim", "clip_id": "c0", "in": 8.0, "out": 8.0}])
    result = validate_change_request(cr, _manifest())
    assert not result.ok


def test_unknown_clip_id_rejected():
    cr = _cr([{"op": "trim", "clip_id": "does_not_exist", "in": 0.0, "out": 1.0}])
    result = validate_change_request(cr, _manifest())
    assert not result.ok
    assert any("clip" in e.lower() for e in result.errors)


def test_cut_source_in_after_out_rejected():
    cr = _cr([{"op": "cut", "source_in": "00:00:10", "source_out": "00:00:05"}])
    result = validate_change_request(cr, _manifest())
    assert not result.ok


def test_crop_box_outside_frame_rejected():
    cr = _cr([{"op": "crop", "clip_id": "c0", "box": {"x": 1800, "y": 0, "w": 400, "h": 200}}])
    result = validate_change_request(cr, _manifest(w=1920, h=1080))
    assert not result.ok
    assert any("frame" in e.lower() or "crop" in e.lower() for e in result.errors)


def test_transition_to_missing_clip_rejected():
    cr = _cr([{"op": "transition", "from": "c0", "to": "c9", "type": "xfade", "duration": 0.4}])
    result = validate_change_request(cr, _manifest())
    assert not result.ok


def test_caption_window_past_duration_rejected():
    cr = _cr(
        [{"op": "caption", "clip_id": "c0", "text": "x", "t": 119.0, "duration": 10.0}]
    )
    result = validate_change_request(cr, _manifest(duration=120.0))
    assert not result.ok


def test_remove_segments_valid_passes():
    cr = _cr([{"op": "remove_segments", "clip_id": "c0",
               "segments": [{"start": 2.0, "end": 4.0}]}])
    assert validate_change_request(cr, _manifest(duration=120.0)).ok


def test_remove_segments_out_of_bounds_rejected():
    cr = _cr([{"op": "remove_segments", "clip_id": "c0",
               "segments": [{"start": 2.0, "end": 999.0}]}])
    result = validate_change_request(cr, _manifest(duration=120.0))
    assert not result.ok


def test_remove_segments_start_after_end_rejected():
    cr = _cr([{"op": "remove_segments", "clip_id": "c0",
               "segments": [{"start": 5.0, "end": 3.0}]}])
    assert not validate_change_request(cr, _manifest()).ok


# --- J/L cuts (audio lead/trail offset) -----------------------------------


def test_jcut_within_bounds_passes():
    cr = _cr([{"op": "jcut", "clip_id": "c0", "lead_seconds": 1.5}])
    assert validate_change_request(cr, _manifest(duration=10.0)).ok


def test_lcut_within_bounds_passes():
    cr = _cr([{"op": "lcut", "clip_id": "c0", "trail_seconds": 0.5}])
    assert validate_change_request(cr, _manifest(duration=10.0)).ok


def test_jcut_offset_beyond_clip_duration_rejected():
    cr = _cr([{"op": "jcut", "clip_id": "c0", "lead_seconds": 999.0}])
    result = validate_change_request(cr, _manifest(duration=10.0))
    assert not result.ok
    assert any("offset" in e.lower() or "duration" in e.lower() for e in result.errors)


def test_lcut_offset_beyond_clip_duration_rejected():
    cr = _cr([{"op": "lcut", "clip_id": "c0", "trail_seconds": 999.0}])
    result = validate_change_request(cr, _manifest(duration=10.0))
    assert not result.ok


def test_jcut_unknown_clip_rejected():
    cr = _cr([{"op": "jcut", "clip_id": "nope", "lead_seconds": 1.0}])
    result = validate_change_request(cr, _manifest())
    assert not result.ok
    assert any("clip" in e.lower() for e in result.errors)


# --- sensitivity (§5: CR label <= source label) ---------------------------


def test_cr_sensitivity_above_source_rejected():
    cr = _cr([{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 1.0}], sensitivity="secret")
    result = validate_change_request(cr, _manifest(sensitivity="internal"))
    assert not result.ok
    assert any("sensitiv" in e.lower() for e in result.errors)


# --- validate_or_raise ----------------------------------------------------


def test_validate_or_raise_raises_compileerror():
    from video_agent.compiler import validate_or_raise

    cr = _cr([{"op": "trim", "clip_id": "nope", "in": 0.0, "out": 1.0}])
    with pytest.raises(CompileError):
        validate_or_raise(cr, _manifest())
