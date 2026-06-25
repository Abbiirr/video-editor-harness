"""Live LLM-planner integration (PLAN_02 §5: untrusted LLM proposes → compiler authorizes).

Hermetic by default: skipped unless VIDEO_AGENT_LIVE=1 and an OpenAI-compatible
gateway is reachable. This is the only test that talks to a real model; it proves
the central thesis end-to-end — a real model's JSON is validated by the same
schema gate as everything else, then rendered deterministically.
"""

import json
import os
import urllib.error
import urllib.request

import pytest

from conftest import requires_ffmpeg

from video_agent.agent import EditSession, LLMPlanner

GATEWAY = os.environ.get("VIDEO_AGENT_GATEWAY", "http://localhost:4000/v1")
MODEL = os.environ.get("VIDEO_AGENT_MODEL", "coding_cloud")
API_KEY = os.environ.get("VIDEO_AGENT_API_KEY", "sk-local")


def _gateway_up() -> bool:
    try:
        urllib.request.urlopen(GATEWAY.rstrip("/") + "/models", timeout=3)
        return True
    except Exception:
        return False


requires_gateway = pytest.mark.skipif(
    os.environ.get("VIDEO_AGENT_LIVE") != "1" or not _gateway_up(),
    reason="set VIDEO_AGENT_LIVE=1 with a reachable OpenAI-compatible gateway",
)


def _complete(system: str, user: str) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode()
    req = urllib.request.Request(
        GATEWAY.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        data = json.load(r)
    return data["choices"][0]["message"]["content"]


@requires_gateway
@requires_ffmpeg
def test_llm_planner_live_proposes_validates_renders(sample_clip, tmp_path):
    planner = LLMPlanner(complete=_complete, model=MODEL)
    session = EditSession(sample_clip, planner=planner)

    # The compiler authorizes whatever the real model proposes (or rejects it).
    step = session.propose(
        "Trim this clip to the first 3 seconds and normalize the audio to -16 LUFS."
    )
    assert step.cr.ops, "model proposed an empty plan"
    assert step.cr_hash.startswith("sha256:")

    out = str(tmp_path / "llm_live.mp4")
    session.render(step, out)
    assert os.path.exists(out)
