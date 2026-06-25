"""Tests for named intent templates (PLAN_02 §5.3)."""

from video_agent.compiler import validate_change_request
from video_agent.schema import EvidenceManifest
from video_agent.templates import (
    TEMPLATES,
    clip_for_shorts,
    interview_to_article,
    list_templates,
    livestream_vod_to_chapters,
    polish_lecture_for_youtube,
    quick_caption,
    tighten,
)


def _manifest(duration=60.0, w=1920, h=1080, leading=2.0, trailing=2.0):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        clips=[{"id": "c0", "source": "lecture.mp4", "start": 0.0, "end": duration}],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
        silences=[
            {"start": 0.0, "end": leading},
            {"start": duration - trailing, "end": duration},
        ],
    )


def test_registry_lists_named_templates():
    names = list_templates()
    assert "polish_lecture_for_youtube" in names
    assert "clip_for_shorts" in names
    assert TEMPLATES["polish_lecture_for_youtube"] is polish_lecture_for_youtube


def test_polish_lecture_removes_silences_and_normalizes():
    m = _manifest(duration=60.0, leading=2.0, trailing=2.0)
    cr = polish_lecture_for_youtube(m)
    ops = {o.op for o in cr.ops}
    assert "remove_segments" in ops  # drops dead air (leading, trailing, interior)
    assert "normalize_audio" in ops
    rm = next(o for o in cr.ops if o.op == "remove_segments")
    assert len(rm.segments) == 2  # both silence spans dropped
    # The template output is itself a valid CR.
    assert validate_change_request(cr, m).ok


def test_tighten_clamps_silence_overrunning_duration():
    # silencedetect can report an end slightly past the container duration.
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=10.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 10.0}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 44100, "ch": 1}]},
        silences=[{"start": 8.0, "end": 10.05}],
    )
    cr = tighten(m)
    rm = next(o for o in cr.ops if o.op == "remove_segments")
    assert rm.segments[0].end <= 10.0 + 1e-9  # clamped to duration
    assert validate_change_request(cr, m).ok  # no longer rejected


def test_tighten_on_fully_silent_clip_keeps_content():
    # If the whole clip is "silent", tighten must NOT remove everything.
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=4.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 4.0}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 44100, "ch": 1}]},
        silences=[{"start": 0.0, "end": 4.017}],
    )
    cr = tighten(m)
    assert not any(o.op == "remove_segments" for o in cr.ops)  # nothing removed
    assert validate_change_request(cr, m).ok


def test_polish_lecture_with_no_silences_still_valid():
    m = _manifest(duration=60.0)
    m.silences = []
    cr = polish_lecture_for_youtube(m)
    assert validate_change_request(cr, m).ok
    assert any(o.op == "normalize_audio" for o in cr.ops)


def test_clip_for_shorts_reframes_and_is_valid():
    m = _manifest(duration=60.0, w=1920, h=1080)
    cr = clip_for_shorts(m, start=5.0, length=15.0)
    ops = [o.op for o in cr.ops]
    assert "trim" in ops
    assert "crop" in ops  # reframed to vertical
    crop = next(o for o in cr.ops if o.op == "crop")
    # 9:16 crop must fit inside a 1920x1080 frame.
    assert crop.box.x + crop.box.w <= 1920
    assert crop.box.y + crop.box.h <= 1080
    assert validate_change_request(cr, m).ok


def test_quick_caption_is_valid():
    m = _manifest()
    cr = quick_caption(m, "Subscribe!", t=1.0, duration=3.0)
    assert any(o.op == "caption" for o in cr.ops)
    assert validate_change_request(cr, m).ok


def test_all_templates_produce_valid_crs():
    m = _manifest()
    for name, fn in TEMPLATES.items():
        cr = fn(m)
        result = validate_change_request(cr, m)
        assert result.ok, f"{name}: {result.errors}"


# --- interview_to_article -------------------------------------------------


def _interview_manifest(duration=120.0):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        clips=[{"id": "c0", "source": "interview.mp4", "start": 0.0, "end": duration}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}]},
        transcript=[
            {"speaker": "S1", "start": 0.0, "end": 10.0, "text": "Welcome to the show."},
            {"speaker": "S2", "start": 10.0, "end": 25.0, "text": "Glad to be here."},
            {"speaker": "S1", "start": 25.0, "end": 40.0, "text": "Let's begin."},
        ],
    )


def test_interview_to_article_chapters_each_speaker_turn():
    m = _interview_manifest()
    cr = interview_to_article(m)
    chapters = [o for o in cr.ops if o.op == "chapter"]
    # One marker per speaker change: S1 -> S2 -> S1 = 3 turns.
    assert [c.title for c in chapters] == ["S1", "S2", "S1"]
    assert any(o.op == "normalize_audio" for o in cr.ops)
    assert validate_change_request(cr, m).ok


def test_interview_to_article_without_transcript_still_valid():
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=30.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 30.0}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}]},
    )
    cr = interview_to_article(m)
    assert any(o.op == "chapter" for o in cr.ops)  # single fallback chapter
    assert validate_change_request(cr, m).ok


# --- livestream_vod_to_chapters -------------------------------------------


def test_livestream_vod_chapters_at_five_minute_intervals():
    # 20-minute VOD with a 30s waiting-room silence at the head.
    m = EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=1200.0,
        clips=[{"id": "c0", "source": "vod.mp4", "start": 0.0, "end": 1200.0}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}]},
        silences=[{"start": 0.0, "end": 30.0}],
    )
    cr = livestream_vod_to_chapters(m)
    chapters = [o for o in cr.ops if o.op == "chapter"]
    assert len(chapters) >= 4  # 0, 300, 600, 900, 1200 → 5 markers across 20 min
    # Markers are spaced 5 minutes apart.
    times = [c.t for c in chapters]
    assert times[1] - times[0] == 300.0
    # The waiting room is dropped.
    assert any(o.op == "remove_segments" for o in cr.ops)
    assert any(o.op == "normalize_audio" for o in cr.ops)
    assert validate_change_request(cr, m).ok


def test_livestream_templates_registered():
    names = list_templates()
    assert "interview_to_article" in names
    assert "livestream_vod_to_chapters" in names
