"""End-to-end: perceive → propose → validate → render, with a REAL ffmpeg run.

This is the load-bearing proof that the video editing agent actually works and
that re-rendering the same CR is frame-identical (PLAN_02 §8.2 determinism).
"""

import json
import subprocess

from conftest import requires_ffmpeg

from video_agent.agent import EditSession, HeuristicPlanner, Step
from video_agent.compiler import validate_or_raise
from video_agent.compiler.ffmpeg_backend import build_ffmpeg_command
from video_agent.schema import ChangeRequest


def _ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def _stream(info, kind):
    return next((s for s in info["streams"] if s["codec_type"] == kind), None)


def _frame_hashes(path):
    """Decoded-frame MD5s — robust determinism check, independent of container muxing."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", path, "-f", "framemd5", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [ln for ln in out.stdout.splitlines() if ln and not ln.startswith("#")]


@requires_ffmpeg
def test_end_to_end_vertical_short_render(sample_clip, tmp_path):
    out = str(tmp_path / "short.mp4")
    session = EditSession(sample_clip, planner=HeuristicPlanner())
    step = session.edit("cut me a vertical tiktok short", out)

    # The plan recorded one auditable, content-addressed step.
    assert len(session.plan.steps) == 1
    assert step.cr_hash.startswith("sha256:")

    info = _ffprobe(out)
    v = _stream(info, "video")
    assert v is not None
    # Reframed to portrait (9:16-ish): height > width.
    assert int(v["height"]) > int(v["width"])
    assert _stream(info, "audio") is not None  # audio preserved


@requires_ffmpeg
def test_end_to_end_tighten_render_is_valid(sample_clip, tmp_path):
    out = str(tmp_path / "tight.mp4")
    session = EditSession(sample_clip)
    session.edit("tighten this and normalize the audio", out)
    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert _stream(info, "audio") is not None
    assert float(info["format"]["duration"]) > 0.5


@requires_ffmpeg
def test_rerender_is_frame_identical(sample_clip, tmp_path):
    session = EditSession(sample_clip)
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[
            {"op": "trim", "clip_id": "c0", "in": 0.0, "out": 3.0},
            {"op": "caption", "clip_id": "c0", "text": "Q3: +12%", "t": 0.0, "duration": 2.0},
            {"op": "normalize_audio", "target_lufs": -16.0},
        ],
    )
    out1, out2 = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    for out in (out1, out2):
        argv = build_ffmpeg_command(cr, session.manifest, sample_clip, out)
        subprocess.run(argv, check=True, capture_output=True)

    assert _frame_hashes(out1) == _frame_hashes(out2)
    assert len(_frame_hashes(out1)) > 0


@requires_ffmpeg
def test_end_to_end_polish_removes_silence_and_shrinks(sample_clip, tmp_path):
    out = str(tmp_path / "polished.mp4")
    session = EditSession(sample_clip)
    src_dur = float(_ffprobe(sample_clip)["format"]["duration"])
    # The sample clip has a ~2s silence at [2,4]; polish must drop it.
    assert any(s.start < 3.0 < s.end for s in session.manifest.silences)
    session.edit("polish this lecture for youtube", out)

    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert _stream(info, "audio") is not None
    out_dur = float(info["format"]["duration"])
    assert out_dur < src_dur - 1.0  # ~2s of dead air removed


@requires_ffmpeg
def test_end_to_end_highlight_short_render(sample_clip, tmp_path):
    out = str(tmp_path / "hl.mp4")
    session = EditSession(sample_clip)
    step = session.edit("pull the best highlight from this", out)  # heuristic → highlights
    assert step.cr.intent == "clip_highlights_for_shorts"
    info = _ffprobe(out)
    v = _stream(info, "video")
    assert v is not None and int(v["height"]) > int(v["width"])  # vertical
    assert _stream(info, "audio") is not None


@requires_ffmpeg
def test_remove_segments_rerender_is_frame_identical(sample_clip, tmp_path):
    session = EditSession(sample_clip)
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[
            {"op": "remove_segments", "clip_id": "c0", "segments": [{"start": 2.0, "end": 4.0}]},
            {"op": "normalize_audio", "target_lufs": -16.0},
        ],
    )
    validate_or_raise(cr, session.manifest)
    step = Step.of("desilence", cr)
    out1, out2 = str(tmp_path / "d1.mp4"), str(tmp_path / "d2.mp4")
    session.render(step, out1)
    session.render(step, out2)
    assert _frame_hashes(out1) == _frame_hashes(out2)


@requires_ffmpeg
def test_zoom_preserves_source_resolution(sample_clip, tmp_path):
    # Regression: zoompan must not silently rescale 320x240 -> its 1280x720 default.
    session = EditSession(sample_clip)  # 320x240
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[{"op": "zoom", "clip_id": "c0", "scale": 1.5, "t": 0.0, "duration": 3.0}],
    )
    validate_or_raise(cr, session.manifest)
    step = session.plan.add(Step.of("zoom", cr))
    out = str(tmp_path / "zoom.mp4")
    session.render(step, out)
    v = _stream(_ffprobe(out), "video")
    assert (int(v["width"]), int(v["height"])) == (320, 240)


@requires_ffmpeg
def test_tighten_on_silent_audio_clip_renders(silent_audio_clip, tmp_path):
    # Regression: silencedetect marks the whole clip silent (and can overrun the
    # duration); tighten must keep content and render, not raise CompileError.
    session = EditSession(silent_audio_clip)
    out = str(tmp_path / "silent_tight.mp4")
    session.edit("tighten this", out)  # must not raise
    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert float(info["format"]["duration"]) > 1.0  # not emptied


@requires_ffmpeg
def test_video_only_source_perceives_and_renders(video_only_clip, tmp_path):
    # PLAN_02 scope: "edit any user-supplied video" — incl. silent b-roll (no audio).
    session = EditSession(video_only_clip)
    m = session.manifest
    assert not m.tracks.audio  # no audio stream detected
    out = str(tmp_path / "vo_out.mp4")
    session.edit("make a vertical tiktok short", out)
    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert _stream(info, "audio") is None  # stays cleanly video-only, no crash


@requires_ffmpeg
def test_video_only_source_with_audio_op_does_not_crash(video_only_clip, tmp_path):
    # A normalize_audio op on a source with no audio must no-op, not fail.
    session = EditSession(video_only_clip)
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[
            {"op": "trim", "clip_id": "c0", "in": 0.0, "out": 2.0},
            {"op": "normalize_audio", "target_lufs": -16.0},
        ],
    )
    validate_or_raise(cr, session.manifest)
    step = session.plan.add(Step.of("trim+normalize on silent clip", cr))
    out = str(tmp_path / "vo_norm.mp4")
    session.render(step, out)
    assert _stream(_ffprobe(out), "video") is not None


@requires_ffmpeg
def test_end_to_end_word_by_word_caption_renders(sample_clip, tmp_path):
    session = EditSession(sample_clip)
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[{
            "op": "caption", "clip_id": "c0", "text": "one two three",
            "style": "word-by-word", "t": 0.0, "duration": 3.0,
            "words": [{"t": 0.0, "w": "one"}, {"t": 1.0, "w": "two"}, {"t": 2.0, "w": "three"}],
        }],
    )
    validate_or_raise(cr, session.manifest)
    step = session.plan.add(Step.of("karaoke captions", cr))
    out = str(tmp_path / "wbw.mp4")
    session.render(step, out)
    info = _ffprobe(out)
    assert _stream(info, "video") is not None


@requires_ffmpeg
def test_end_to_end_chapters_are_written(sample_clip, tmp_path):
    session = EditSession(sample_clip)
    cr = ChangeRequest(
        project_hash=session.manifest.project_hash,
        ops=[
            {"op": "chapter", "t": 0.0, "title": "Intro"},
            {"op": "chapter", "t": 3.0, "title": "Main"},
        ],
    )
    validate_or_raise(cr, session.manifest)
    step = session.plan.add(Step.of("add chapters", cr))
    out = str(tmp_path / "chapters.mp4")
    session.render(step, out)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_chapters", out],
        check=True, capture_output=True, text=True,
    )
    chapters = json.loads(probe.stdout)["chapters"]
    assert len(chapters) == 2
    titles = [c["tags"].get("title") for c in chapters]
    assert titles == ["Intro", "Main"]


def _transition_step(manifest):
    cr = ChangeRequest(
        project_hash=manifest.project_hash,
        ops=[{"op": "transition", "from": "c0", "to": "c1", "type": "xfade", "duration": 0.5}],
    )
    validate_or_raise(cr, manifest)  # compiler authorizes the multi-clip CR
    return Step.of("crossfade the two clips", cr)


@requires_ffmpeg
def test_end_to_end_transition_render(two_clips, tmp_path):
    session = EditSession(two_clips)
    step = session.plan.add(_transition_step(session.manifest))
    out = str(tmp_path / "xf.mp4")
    session.render(step, out)

    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert _stream(info, "audio") is not None
    # 3s + 3s clips with a 0.5s crossfade → ~5.5s timeline.
    assert 5.0 < float(info["format"]["duration"]) < 6.0


@requires_ffmpeg
def test_end_to_end_chained_transition_render(three_clips, tmp_path):
    session = EditSession(three_clips)
    m = session.manifest
    cr = ChangeRequest(
        project_hash=m.project_hash,
        ops=[
            {"op": "transition", "from": "c0", "to": "c1", "type": "xfade", "duration": 0.5},
            {"op": "transition", "from": "c1", "to": "c2", "type": "dissolve", "duration": 0.5},
        ],
    )
    validate_or_raise(cr, m)
    step = session.plan.add(Step.of("cross-cut three shots", cr))
    out = str(tmp_path / "chain.mp4")
    session.render(step, out)

    info = _ffprobe(out)
    assert _stream(info, "video") is not None
    assert _stream(info, "audio") is not None
    # 3 x 3s clips with two 0.5s crossfades → ~8s.
    assert 7.5 < float(info["format"]["duration"]) < 8.5


@requires_ffmpeg
def test_transition_rerender_is_frame_identical(two_clips, tmp_path):
    session = EditSession(two_clips)
    step = _transition_step(session.manifest)
    out1, out2 = str(tmp_path / "t1.mp4"), str(tmp_path / "t2.mp4")
    session.render(step, out1)
    session.render(step, out2)
    assert _frame_hashes(out1) == _frame_hashes(out2)
    assert len(_frame_hashes(out1)) > 0


@requires_ffmpeg
def test_compiler_rejects_attack_cr_before_render(sample_clip, tmp_path):
    # A planner that tries to reference a non-existent clip must be stopped by
    # the compiler, never reaching ffmpeg.
    import pytest

    from video_agent.compiler import CompileError

    session = EditSession(sample_clip)

    class EvilPlanner:
        def propose(self, request, manifest):
            return ChangeRequest(
                project_hash=manifest.project_hash,
                ops=[{"op": "trim", "clip_id": "c999", "in": 0.0, "out": 1.0}],
            )

    session.planner = EvilPlanner()
    with pytest.raises(CompileError):
        session.propose("trim something that does not exist")
