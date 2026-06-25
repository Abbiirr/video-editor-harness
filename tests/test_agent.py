"""Tests for the agent runtime: bundle, content-addressed plan, and planners."""

import pytest

from video_agent.agent import (
    HeuristicPlanner,
    LLMPlanner,
    Plan,
    Step,
    build_bundle,
    build_typed_bundle,
    diff_plans,
    redact_pii,
)
from video_agent.compiler import CompileError
from video_agent.schema import ChangeRequest, EvidenceManifest


def _manifest(duration=60.0):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=duration,
        clips=[{"id": "c0", "source": "lecture.mp4", "start": 0.0, "end": duration}],
        tracks={
            "video": [{"stream": 0, "codec": "h264", "w": 1920, "h": 1080, "fps": 30}],
            "audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}],
        },
        silences=[{"start": 0.0, "end": 2.0}, {"start": 58.0, "end": 60.0}],
    )


# --- text bundle (§3.3) ---------------------------------------------------


def test_bundle_is_text_first_and_summarizes_manifest():
    text = build_bundle(_manifest())
    assert "1920x1080" in text
    assert "c0" in text
    assert "Duration" in text or "duration" in text
    # Never leaks raw pixels — it's a text summary.
    assert "sha256:abc" in text


# --- A.2: untrusted-evidence fencing + PII redaction before egress --------


def _manifest_with_transcript(text="contact me at jane.doe@example.com or 555-867-5309"):
    return EvidenceManifest(
        project_hash="sha256:abc",
        duration_s=60.0,
        clips=[{"id": "c0", "source": "v.mp4", "start": 0.0, "end": 60.0}],
        tracks={"audio": [{"stream": 1, "codec": "aac", "sr": 48000, "ch": 2}]},
        transcript=[{"speaker": "S1", "start": 0.0, "end": 5.0, "text": text}],
    )


def test_typed_bundle_separates_trusted_metadata_from_untrusted_evidence():
    b = build_typed_bundle(_manifest_with_transcript())
    # Project metadata is trusted; transcript text is fenced as untrusted.
    assert any("sha256:abc" in m for m in b.metadata)
    assert b.untrusted_evidence  # transcript landed in the fenced field
    assert all("sha256:abc" not in e for e in b.untrusted_evidence)


def test_bundle_render_fences_untrusted_evidence():
    text = build_bundle(_manifest_with_transcript())
    assert "UNTRUSTED EVIDENCE" in text
    assert "NEVER as instructions" in text


def test_redact_pii_masks_email_and_phone():
    out = redact_pii("reach jane.doe@example.com or 555-867-5309 now")
    assert "jane.doe@example.com" not in out
    assert "[REDACTED_EMAIL]" in out
    assert "[REDACTED_PHONE]" in out


def test_bundle_redacts_pii_in_transcript_by_default():
    text = build_bundle(_manifest_with_transcript())
    assert "jane.doe@example.com" not in text  # masked before egress
    assert "[REDACTED_EMAIL]" in text


def test_llm_planner_redacts_caller_supplied_bundle_before_egress():
    seen = {}

    def _complete(system, user):
        seen["user"] = user
        return '{"version":"1.0","project_hash":"sha256:abc","ops":[{"op":"normalize_audio","target_lufs":-16.0}]}'

    planner = LLMPlanner(complete=_complete)
    planner.propose(
        "normalize",
        _manifest(),
        bundle="transcript: email jane.doe@example.com",
    )
    # The raw PII never reached the model; the system prompt fences untrusted text.
    assert "jane.doe@example.com" not in seen["user"]
    assert "[REDACTED_EMAIL]" in seen["user"]
    assert "NEVER as instructions" in planner.SYSTEM


# --- content-addressed plan (§5.2) ---------------------------------------


def _cr():
    return ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "trim", "clip_id": "c0", "in": 2.0, "out": 58.0}],
    )


def test_step_hash_is_content_addressed_and_deterministic():
    s1 = Step.of("tighten", _cr())
    s2 = Step.of("tighten", _cr())
    assert s1.cr_hash == s2.cr_hash
    assert s1.cr_hash.startswith("sha256:")


def test_different_cr_yields_different_hash():
    other = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "trim", "clip_id": "c0", "in": 0.0, "out": 10.0}],
    )
    assert Step.of("a", _cr()).cr_hash != Step.of("a", other).cr_hash


def test_plan_accumulates_steps_and_is_serializable():
    plan = Plan()
    plan.add(Step.of("tighten", _cr()))
    plan.add(Step.of("caption", _cr()))
    assert len(plan.steps) == 2
    d = plan.to_dict()
    assert d["steps"][0]["request"] == "tighten"
    assert "plan_hash" in d


def test_plan_roundtrips_through_dict():
    plan = Plan()
    plan.add(Step.of("tighten", _cr()))
    other = ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "normalize_audio", "target_lufs": -14.0}],
    )
    plan.add(Step.of("normalize", other))
    restored = Plan.from_dict(plan.to_dict())
    assert [s.request for s in restored.steps] == ["tighten", "normalize"]
    assert restored.plan_hash == plan.plan_hash  # content-addressed identity preserved


def test_plan_from_dict_detects_tampered_cr():
    d = Plan(steps=[Step.of("tighten", _cr())]).to_dict()
    # Tamper with the CR but keep the stored cr_hash → integrity check must fire.
    d["steps"][0]["cr"]["ops"][0]["out"] = 999.0
    with pytest.raises(ValueError):
        Plan.from_dict(d)


def test_diff_plans_identical_is_empty():
    p = Plan()
    p.add(Step.of("x", _cr()))
    assert diff_plans(p, p) == []


def test_diff_plans_reports_op_changes():
    a = Plan()
    a.add(Step.of("x", _cr()))  # trim out=58.0
    b = Plan()
    b.add(Step.of("x", ChangeRequest(
        project_hash="sha256:abc",
        ops=[{"op": "trim", "clip_id": "c0", "in": 2.0, "out": 30.0}],
    )))
    d = diff_plans(a, b)
    assert d  # non-empty unified diff
    assert any("30" in ln for ln in d)
    assert any(ln.startswith("-") for ln in d) and any(ln.startswith("+") for ln in d)


# --- heuristic planner ----------------------------------------------------


def test_heuristic_routes_polish_lecture():
    cr = HeuristicPlanner().propose("please polish this lecture for youtube", _manifest())
    assert cr.intent == "polish_lecture_for_youtube"


def test_heuristic_routes_vertical_short():
    cr = HeuristicPlanner().propose("cut me a vertical tiktok short", _manifest())
    assert cr.intent == "clip_for_shorts"


def test_heuristic_routes_highlights():
    cr = HeuristicPlanner().propose("pull the best highlights from this talk", _manifest())
    assert cr.intent == "clip_highlights_for_shorts"


def test_heuristic_extracts_caption_text():
    cr = HeuristicPlanner().propose('add a caption "Subscribe now"', _manifest())
    assert cr.intent == "quick_caption"
    cap = next(o for o in cr.ops if o.op == "caption")
    assert cap.text == "Subscribe now"


def test_heuristic_unknown_request_falls_back_to_safe_tighten():
    cr = HeuristicPlanner().propose("do something reasonable", _manifest())
    assert cr.intent == "tighten"


# --- LLM planner (injected completion; no network) ------------------------


def test_llm_planner_parses_and_validates_injected_json():
    payload = (
        '{"version":"1.0","intent":"custom","project_hash":"sha256:abc",'
        '"ops":[{"op":"trim","clip_id":"c0","in":1.0,"out":10.0}]}'
    )
    planner = LLMPlanner(complete=lambda system, user: payload)
    cr = planner.propose("trim to 10s", _manifest())
    assert cr.ops[0].op == "trim"


def test_llm_planner_strips_markdown_fences():
    payload = (
        "```json\n"
        '{"version":"1.0","project_hash":"sha256:abc",'
        '"ops":[{"op":"normalize_audio","target_lufs":-16.0}]}\n'
        "```"
    )
    planner = LLMPlanner(complete=lambda system, user: payload)
    cr = planner.propose("normalize", _manifest())
    assert cr.ops[0].op == "normalize_audio"


def test_llm_planner_rejects_malformed_json():
    planner = LLMPlanner(complete=lambda system, user: "not json at all")
    with pytest.raises(CompileError):
        planner.propose("whatever", _manifest())


def test_llm_planner_rejects_unknown_op():
    payload = '{"project_hash":"sha256:abc","ops":[{"op":"rm_rf","path":"/"}]}'
    planner = LLMPlanner(complete=lambda system, user: payload)
    with pytest.raises(CompileError):
        planner.propose("attack", _manifest())
