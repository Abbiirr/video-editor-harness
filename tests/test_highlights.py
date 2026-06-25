"""Tests for highlight extraction (PLAN_02 §5.3 clip_highlights_for_shorts).

The 'best' scoring here is a deterministic acoustic heuristic — speech density
(fraction of non-silence) — NOT semantic. Honest about the limit; useful for
'pull the talkiest N windows and reframe them vertical'.
"""

from video_agent.compiler import validate_change_request
from video_agent.schema import EvidenceManifest
from video_agent.templates import (
    clip_highlights_for_shorts,
    highlight_plan,
    score_highlights,
)


def _manifest(duration=30.0, w=1920, h=1080, silences=None):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        clips=[{"id": "c0", "source": "talk.mp4", "start": 0.0, "end": duration}],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": w, "h": h, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
        silences=silences or [],
    )


def test_score_highlights_prefers_speech_dense_windows():
    # First 10s is all silence; the rest is speech.
    m = _manifest(duration=30.0, silences=[{"start": 0.0, "end": 10.0}])
    hs = score_highlights(m, length=10.0, k=2, step=10.0)
    assert len(hs) == 2
    # The dead-air window [0,10] must not be chosen.
    assert all(h.start >= 10.0 for h in hs)
    # Returned in chronological order.
    assert hs[0].start < hs[1].start


def test_score_highlights_handles_short_source():
    m = _manifest(duration=5.0)
    hs = score_highlights(m, length=60.0, k=5)
    assert len(hs) == 1
    assert hs[0].start == 0.0 and hs[0].end == 5.0


def test_clip_highlights_returns_valid_vertical_cr():
    m = _manifest(duration=30.0)
    cr = clip_highlights_for_shorts(m, length=10.0)
    ops = [o.op for o in cr.ops]
    assert "trim" in ops and "crop" in ops
    crop = next(o for o in cr.ops if o.op == "crop")
    assert crop.box.h > crop.box.w  # vertical
    assert validate_change_request(cr, m).ok


def test_highlight_plan_returns_k_nonoverlapping_valid_crs():
    m = _manifest(duration=30.0, silences=[{"start": 0.0, "end": 5.0}])
    crs = highlight_plan(m, k=2, length=10.0)
    assert len(crs) == 2
    for cr in crs:
        assert validate_change_request(cr, m).ok
    # trims do not overlap
    trims = [next(o for o in cr.ops if o.op == "trim") for cr in crs]
    trims.sort(key=lambda t: t.in_)
    assert trims[0].out <= trims[1].in_ + 1e-6
