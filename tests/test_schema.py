"""Tests for the typed Change Request schema (PLAN_02 §2.2)."""

import pytest
from pydantic import ValidationError

from video_agent.schema import ChangeRequest, parse_change_request


def test_minimal_valid_change_request_parses():
    cr = ChangeRequest(
        version="1.0",
        intent="polish_lecture_for_youtube",
        project_hash="sha256:abc123",
        ops=[{"op": "trim", "clip_id": "c0", "in": 0.4, "out": 12.0}],
    )
    assert cr.version == "1.0"
    assert cr.intent == "polish_lecture_for_youtube"
    assert len(cr.ops) == 1
    assert cr.ops[0].op == "trim"


def test_unknown_op_type_is_rejected():
    with pytest.raises(ValidationError):
        ChangeRequest(
            version="1.0",
            project_hash="sha256:abc",
            ops=[{"op": "rm_rf_slash", "path": "/"}],
        )


def test_shell_like_fields_are_rejected_by_schema():
    # PLAN_02 §5: the schema must reject shell/path/command fields anywhere in an op.
    with pytest.raises(ValidationError):
        ChangeRequest(
            version="1.0",
            project_hash="sha256:abc",
            ops=[{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 1.0, "shell": "rm -rf /"}],
        )


def test_parse_from_json_dict_roundtrips():
    payload = {
        "version": "1.0",
        "project_hash": "sha256:deadbeef",
        "ops": [
            {"op": "trim", "clip_id": "c0", "in": 0.0, "out": 5.0},
            {"op": "normalize_audio", "target_lufs": -16.0},
            {"op": "caption", "clip_id": "c0", "text": "Hello world", "t": 0.0, "duration": 2.0},
        ],
    }
    cr = parse_change_request(payload)
    assert [o.op for o in cr.ops] == ["trim", "normalize_audio", "caption"]
    # Round-trips back to a plain dict cleanly.
    again = cr.model_dump(exclude_none=True)
    assert again["ops"][0]["out"] == 5.0


def test_remove_segments_op_parses():
    cr = ChangeRequest(
        version="1.0",
        project_hash="sha256:abc",
        ops=[
            {
                "op": "remove_segments",
                "clip_id": "c0",
                "segments": [{"start": 2.0, "end": 4.0}, {"start": 31.0, "end": 33.2}],
            }
        ],
    )
    assert cr.ops[0].op == "remove_segments"
    assert cr.ops[0].segments[1].end == 33.2


def test_jcut_and_lcut_ops_parse():
    cr = ChangeRequest(
        version="1.0",
        project_hash="sha256:abc",
        ops=[
            {"op": "jcut", "clip_id": "c0", "lead_seconds": 1.5},
            {"op": "lcut", "clip_id": "c0", "trail_seconds": 0.5},
        ],
    )
    assert [o.op for o in cr.ops] == ["jcut", "lcut"]
    assert cr.ops[0].lead_seconds == 1.5
    assert cr.ops[1].trail_seconds == 0.5


def test_jcut_rejects_non_positive_lead():
    with pytest.raises(ValidationError):
        ChangeRequest(
            version="1.0",
            project_hash="sha256:abc",
            ops=[{"op": "jcut", "clip_id": "c0", "lead_seconds": 0.0}],
        )


def test_broll_source_is_optional_and_parses():
    cr = ChangeRequest(
        version="1.0",
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:01", "out": "00:00:03",
              "query": "skyline", "source": "assets/b.mp4"}],
    )
    assert cr.ops[0].source == "assets/b.mp4"
    # source defaults to None when omitted (parse-only stub).
    cr2 = ChangeRequest(
        version="1.0",
        project_hash="sha256:abc",
        ops=[{"op": "broll", "in": "00:00:01", "out": "00:00:03", "query": "skyline"}],
    )
    assert cr2.ops[0].source is None


def test_published_json_schema_is_available():
    schema = ChangeRequest.model_json_schema()
    assert schema["title"] == "ChangeRequest"
    assert "ops" in schema["properties"]
