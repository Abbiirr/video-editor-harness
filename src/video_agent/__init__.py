"""video-agent — an agentic, auditable, deterministic video editing agent.

Architecture (PLAN_02): the LLM is a *proposer* that emits typed Change Requests;
a non-LLM *compiler* validates them against a closed op grammar and renders with
FFmpeg. The model never touches raw pixels or a shell.
"""

__version__ = "0.1.0"
