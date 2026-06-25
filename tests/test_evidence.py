"""Tests for the Evidence Manifest (PLAN_02 §3.1) — the text-first perception output."""

import pytest
from pydantic import ValidationError

from video_agent.schema import EvidenceManifest


def test_minimal_manifest_with_one_clip():
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=120.0,
        clips=[{"id": "c0", "source": "lecture.mp4", "start": 0.0, "end": 120.0}],
    )
    assert m.duration_s == 120.0
    assert m.clip_ids() == {"c0"}


def test_manifest_carries_general_video_evidence():
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=10.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 10.0}],
        silences=[{"start": 3.0, "end": 5.0}],
        scenes=[{"id": "s0", "start": 0.0, "end": 4.0, "method": "ffmpeg.scene"}],
        transcript=[{"speaker": "S1", "start": 0.2, "end": 4.1, "text": "hi", "lang": "en"}],
    )
    assert m.silences[0].end == 5.0
    assert m.scenes[0].id == "s0"
    assert m.transcript[0].text == "hi"


def test_negative_duration_rejected():
    with pytest.raises(ValidationError):
        EvidenceManifest(project_hash="sha256:x", duration_s=-1.0)
