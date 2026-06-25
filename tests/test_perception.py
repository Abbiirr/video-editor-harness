"""Tests for the perception pipeline → Evidence Manifest (PLAN_02 §3)."""

from video_agent.perception import build_manifest, parse_silencedetect
from video_agent.schema import EvidenceManifest

from conftest import requires_ffmpeg


def test_parse_silencedetect_extracts_spans():
    stderr = (
        "[silencedetect @ 0x55] silence_start: 2.0\n"
        "frame= 120\n"
        "[silencedetect @ 0x55] silence_end: 4.012 | silence_duration: 2.012\n"
    )
    spans = parse_silencedetect(stderr)
    assert len(spans) == 1
    assert spans[0].start == 2.0
    assert round(spans[0].end, 2) == 4.01


def test_parse_silencedetect_handles_unterminated_span():
    # silence that runs to EOF has a start but no end — must not crash.
    stderr = "[silencedetect @ 0x55] silence_start: 5.5\n"
    spans = parse_silencedetect(stderr)
    assert spans == []  # only completed spans are reported


@requires_ffmpeg
def test_build_manifest_structural(sample_clip):
    m = build_manifest(sample_clip)
    assert isinstance(m, EvidenceManifest)
    assert 5.5 < m.duration_s < 6.5
    assert m.tracks.video and m.tracks.video[0].w == 320 and m.tracks.video[0].h == 240
    assert m.tracks.audio  # has an audio stream
    assert m.clip_ids() == {"c0"}
    assert m.clip("c0").end > 5.5


@requires_ffmpeg
def test_build_manifest_project_hash_is_content_addressed(sample_clip):
    a = build_manifest(sample_clip).project_hash
    b = build_manifest(sample_clip).project_hash
    assert a == b
    assert a.startswith("sha256:")


@requires_ffmpeg
def test_build_manifest_detects_the_silence(sample_clip):
    m = build_manifest(sample_clip, detect_silences=True)
    # The crafted 2s–4s silence should be detected.
    assert any(s.start < 3.0 < s.end for s in m.silences)


@requires_ffmpeg
def test_build_manifest_from_two_sources(two_clips):
    m = build_manifest(two_clips)
    assert m.clip_ids() == {"c0", "c1"}
    assert m.clip("c0").source.endswith("a.mp4")
    assert m.clip("c1").source.endswith("b.mp4")
    # Timeline duration is the sum of the two ~3s clips.
    assert 5.5 < m.duration_s < 6.5
    assert m.project_hash.startswith("sha256:")
