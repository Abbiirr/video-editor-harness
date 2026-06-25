"""Tests for the video-agent CLI."""

import json
import os
import subprocess

import pytest

from conftest import requires_ffmpeg

from video_agent.cli import EgressDenied, main, require_egress_approval


def _frame_hashes(path):
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", path, "-f", "framemd5", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [ln for ln in out.stdout.splitlines() if ln and not ln.startswith("#")]


def test_cli_templates_lists(capsys):
    rc = main(["templates"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "polish_lecture_for_youtube" in out


@requires_ffmpeg
def test_cli_perceive_prints_bundle(sample_clip, capsys):
    rc = main(["perceive", sample_clip])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Duration" in out
    assert "320x240" in out


@requires_ffmpeg
def test_cli_edit_renders_output(sample_clip, tmp_path, capsys):
    out_path = str(tmp_path / "out.mp4")
    rc = main(["edit", sample_clip, "tighten this", "-o", out_path])
    assert rc == 0
    assert os.path.exists(out_path)
    # Prints the auditable plan as JSON.
    printed = capsys.readouterr().out
    assert "plan_hash" in printed


@requires_ffmpeg
def test_cli_highlights_renders_multiple(sample_clip, tmp_path, capsys):
    rc = main(["highlights", sample_clip, "-k", "2", "--length", "3", "--outdir", str(tmp_path)])
    assert rc == 0
    files = sorted(tmp_path.glob("highlight_*.mp4"))
    assert len(files) >= 1
    assert "count" in capsys.readouterr().out


@requires_ffmpeg
def test_cli_edit_save_then_replay_is_frame_identical(sample_clip, tmp_path):
    plan_path = str(tmp_path / "plan.json")
    out1, out2 = str(tmp_path / "o1.mp4"), str(tmp_path / "o2.mp4")
    assert main(["edit", sample_clip, "tighten this", "-o", out1, "--save", plan_path]) == 0
    assert os.path.exists(plan_path)
    # Replay the saved, content-addressed plan → byte-identical re-render (audit claim).
    assert main(["replay", plan_path, sample_clip, "-o", out2]) == 0
    assert _frame_hashes(out1) == _frame_hashes(out2)


@requires_ffmpeg
def test_cli_replay_rejects_tampered_plan(sample_clip, tmp_path):
    plan_path = str(tmp_path / "plan.json")
    out1 = str(tmp_path / "o1.mp4")
    main(["edit", sample_clip, "tighten this", "-o", out1, "--save", plan_path])
    # Tamper with the saved CR but keep its hash → replay must refuse.
    data = json.loads(open(plan_path).read())
    data["steps"][0]["cr"]["ops"][-1]["target_lufs"] = 0.0
    open(plan_path, "w").write(json.dumps(data))
    rc = main(["replay", plan_path, sample_clip, "-o", str(tmp_path / "o2.mp4")])
    assert rc != 0


def _write_plan(path, ops):
    from video_agent.agent import Plan, Step
    from video_agent.schema import ChangeRequest

    p = Plan()
    p.add(Step.of("edit", ChangeRequest(project_hash="sha256:x", ops=ops)))
    open(path, "w").write(json.dumps(p.to_dict()))


def test_cli_diff_identical_returns_zero(tmp_path, capsys):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    ops = [{"op": "normalize_audio", "target_lufs": -16.0}]
    _write_plan(a, ops)
    _write_plan(b, ops)
    rc = main(["diff", a, b])
    assert rc == 0
    assert "identical" in capsys.readouterr().out


def test_cli_diff_different_returns_one(tmp_path, capsys):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    _write_plan(a, [{"op": "normalize_audio", "target_lufs": -16.0}])
    _write_plan(b, [{"op": "normalize_audio", "target_lufs": -12.0}])
    rc = main(["diff", a, b])
    assert rc == 1
    out = capsys.readouterr().out
    assert "-12" in out and ("-16" in out)


@requires_ffmpeg
def test_cli_trailer_crosscuts_multiple_clips(three_clips, tmp_path):
    out = str(tmp_path / "trailer.mp4")
    rc = main(["trailer", *three_clips, "-o", out, "--duration", "0.5"])
    assert rc == 0
    assert os.path.exists(out)


@requires_ffmpeg
def test_cli_perceive_can_write_manifest_json(sample_clip, tmp_path):
    mpath = str(tmp_path / "manifest.json")
    rc = main(["perceive", sample_clip, "--out", mpath])
    assert rc == 0
    data = json.loads(open(mpath).read())
    assert data["duration_s"] > 0
    assert data["clips"][0]["id"] == "c0"


# --- Tier 0b: egress / approval gate around the cloud planner -------------


def test_egress_gate_denies_by_default(monkeypatch):
    # No env opt-in and a non-interactive confirm → refused.
    monkeypatch.delenv("VIDEO_AGENT_ALLOW_EGRESS", raising=False)
    with pytest.raises(EgressDenied):
        require_egress_approval(confirm=lambda: False)


def test_egress_gate_env_opt_in_allows(monkeypatch):
    monkeypatch.setenv("VIDEO_AGENT_ALLOW_EGRESS", "1")
    # Confirm is never consulted when the env opt-in is set.
    require_egress_approval(confirm=lambda: (_ for _ in ()).throw(AssertionError("prompted")))


def test_egress_gate_interactive_confirm_allows(monkeypatch):
    monkeypatch.delenv("VIDEO_AGENT_ALLOW_EGRESS", raising=False)
    require_egress_approval(confirm=lambda: True)  # operator said yes


def test_cli_edit_llm_planner_without_approval_is_refused(monkeypatch, tmp_path):
    # An --planner llm run with no approval must be refused before anything leaves.
    monkeypatch.delenv("VIDEO_AGENT_ALLOW_EGRESS", raising=False)
    # No TTY in the test runner, so the interactive confirm self-denies.
    rc = main(["edit", "missing.mp4", "tighten", "-o", str(tmp_path / "o.mp4"), "--planner", "llm"])
    assert rc == 3  # refused, not rendered
