"""video-agent CLI.

    video-agent templates
    video-agent perceive <src> [--out manifest.json]
    video-agent edit <src> "<request>" -o out.mp4 [--planner heuristic|llm]
    video-agent validate <cr.json> --manifest <manifest.json>

The default planner is the deterministic heuristic one, so the CLI runs fully
offline. Pass ``--planner llm`` (with OPENAI_API_KEY set) to use a cloud model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from video_agent.agent import EditSession, HeuristicPlanner
from video_agent.agent.bundle import build_bundle
from video_agent.compiler import CompileError, validate_change_request, validate_or_raise
from video_agent.perception import build_manifest
from video_agent.schema import EvidenceManifest, parse_change_request
from video_agent.templates import list_templates


class EgressDenied(Exception):
    """Raised when a cloud planner is requested without egress approval."""


def require_egress_approval(*, confirm=None) -> None:
    """Deny-by-default gate before any Bundle leaves the box (Tier 0b).

    The ``--planner llm`` path ships the project Bundle to a cloud model. That is
    the one structurally-absent link in the OCR→exfil chain, so it is refused
    unless the operator explicitly opts in, by *either*:

    * setting ``VIDEO_AGENT_ALLOW_EGRESS=1`` (the scriptable opt-in), or
    * answering an interactive y/N prompt at a TTY.

    A non-interactive run (no TTY, no env opt-in) is always refused — silence is
    never consent. ``confirm`` is injected only by tests.
    """

    if os.environ.get("VIDEO_AGENT_ALLOW_EGRESS") == "1":
        return

    prompt = confirm if confirm is not None else _tty_confirm
    if prompt():
        return

    raise EgressDenied(
        "cloud planner refused: --planner llm ships the project Bundle off-box. "
        "Approve egress with VIDEO_AGENT_ALLOW_EGRESS=1 (or confirm interactively)."
    )


def _tty_confirm() -> bool:  # pragma: no cover - interactive only
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        return False
    sys.stderr.write(
        "About to send the project Bundle to a cloud model (--planner llm). "
        "Approve egress? [y/N] "
    )
    sys.stderr.flush()
    answer = sys.stdin.readline().strip().lower()
    return answer in ("y", "yes")


def _make_llm_planner():  # pragma: no cover - exercised only with a live key
    from openai import OpenAI

    client = OpenAI()
    model = os.environ.get("VIDEO_AGENT_MODEL", "gpt-4o")

    def complete(system: str, user: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    from video_agent.agent import LLMPlanner

    return LLMPlanner(complete=complete, model=model)


def _cmd_templates(_args) -> int:
    for name in list_templates():
        print(name)
    return 0


def _cmd_perceive(args) -> int:
    manifest = build_manifest(args.src, detect_scenes_pass=args.scenes)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(manifest.model_dump_json(indent=2))
    print(build_bundle(manifest))
    return 0


def _cmd_edit(args) -> int:
    if args.planner == "llm":
        try:
            require_egress_approval()
        except EgressDenied as exc:
            print(f"egress denied: {exc}", file=sys.stderr)
            return 3
        planner = _make_llm_planner()
    else:
        planner = HeuristicPlanner()
    session = EditSession(args.src, planner=planner)
    try:
        session.edit(args.request, args.out, crf=args.crf, preset=args.preset)
    except CompileError as exc:
        print(f"compiler rejected the plan: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "save", None):
        with open(args.save, "w") as fh:
            fh.write(json.dumps(session.plan.to_dict(), indent=2))
    print(json.dumps(session.plan.to_dict(), indent=2))
    print(f"rendered -> {args.out}", file=sys.stderr)
    return 0


def _cmd_highlights(args) -> int:
    import os

    from video_agent.agent import EditSession, Step
    from video_agent.compiler import validate_or_raise
    from video_agent.templates import highlight_plan

    session = EditSession(args.src)
    crs = highlight_plan(session.manifest, k=args.k, length=args.length)
    os.makedirs(args.outdir, exist_ok=True)
    outputs: list[str] = []
    for i, cr in enumerate(crs):
        validate_or_raise(cr, session.manifest)  # compiler authorizes each clip
        step = Step.of(f"highlight {i}", cr)
        out = os.path.join(args.outdir, f"highlight_{i:02d}.mp4")
        session.render(step, out)
        outputs.append(out)
    print(json.dumps({"count": len(outputs), "outputs": outputs}, indent=2))
    return 0


def _cmd_trailer(args) -> int:
    from video_agent.agent import EditSession, Step
    from video_agent.templates import make_me_a_trailer

    session = EditSession(args.srcs)
    cr = make_me_a_trailer(session.manifest, duration=args.duration)
    validate_or_raise(cr, session.manifest)
    step = session.plan.add(Step.of("trailer", cr))
    session.render(step, args.out)
    print(json.dumps(session.plan.to_dict(), indent=2))
    print(f"rendered -> {args.out}", file=sys.stderr)
    return 0


def _cmd_replay(args) -> int:
    from video_agent.agent import EditSession
    from video_agent.agent.plan import Plan

    try:
        plan = Plan.from_dict(json.loads(open(args.plan).read()))  # integrity-checked
    except ValueError as exc:
        print(f"plan integrity error: {exc}", file=sys.stderr)
        return 2
    if not plan.steps:
        print("plan has no steps to replay", file=sys.stderr)
        return 2

    step = plan.steps[args.step]
    session = EditSession(args.srcs)
    if step.cr.project_hash != session.manifest.project_hash:
        print(
            f"warning: source project_hash {session.manifest.project_hash} != "
            f"plan's {step.cr.project_hash}; rendering anyway",
            file=sys.stderr,
        )
    try:
        validate_or_raise(step.cr, session.manifest)
    except CompileError as exc:
        print(f"compiler rejected the replayed step: {exc}", file=sys.stderr)
        return 2
    session.render(step, args.out)
    print(json.dumps({"replayed_step": args.step, "cr_hash": step.cr_hash, "out": args.out}, indent=2))
    return 0


def _cmd_diff(args) -> int:
    from video_agent.agent import diff_plans
    from video_agent.agent.plan import Plan

    try:
        a = Plan.from_dict(json.loads(open(args.plan_a).read()))
        b = Plan.from_dict(json.loads(open(args.plan_b).read()))
    except ValueError as exc:
        print(f"plan integrity error: {exc}", file=sys.stderr)
        return 2
    lines = diff_plans(a, b, label_a=args.plan_a, label_b=args.plan_b)
    if not lines:
        print("plans are identical")
        return 0
    for ln in lines:
        print(ln)
    return 1


def _cmd_validate(args) -> int:
    cr = parse_change_request(json.loads(open(args.cr).read()))
    manifest = EvidenceManifest.model_validate_json(open(args.manifest).read())
    result = validate_change_request(cr, manifest)
    if result.ok:
        print("OK")
        return 0
    for err in result.errors:
        print(f"REJECT: {err}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="video-agent", description="Agentic, auditable video editing.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("templates", help="list named intent templates").set_defaults(func=_cmd_templates)

    pp = sub.add_parser("perceive", help="build the Evidence Manifest / bundle")
    pp.add_argument("src")
    pp.add_argument("--out", help="write the manifest JSON here")
    pp.add_argument("--scenes", action="store_true", help="run scene detection")
    pp.set_defaults(func=_cmd_perceive)

    pe = sub.add_parser("edit", help="perceive → propose → validate → render")
    pe.add_argument("src")
    pe.add_argument("request")
    pe.add_argument("-o", "--out", required=True)
    pe.add_argument("--planner", choices=["heuristic", "llm"], default="heuristic")
    pe.add_argument("--crf", type=int, default=18)
    pe.add_argument("--preset", default="medium")
    pe.add_argument("--save", help="write the auditable plan JSON to this path")
    pe.set_defaults(func=_cmd_edit)

    pr = sub.add_parser("replay", help="re-render a saved plan (verifies its integrity)")
    pr.add_argument("plan")
    pr.add_argument("srcs", nargs="+")
    pr.add_argument("-o", "--out", required=True)
    pr.add_argument("--step", type=int, default=0)
    pr.set_defaults(func=_cmd_replay)

    ph = sub.add_parser("highlights", help="pull K best vertical shorts (acoustic scoring)")
    ph.add_argument("src")
    ph.add_argument("-k", type=int, default=5)
    ph.add_argument("--length", type=float, default=60.0)
    ph.add_argument("--outdir", default="highlights_out")
    ph.set_defaults(func=_cmd_highlights)

    pt = sub.add_parser("trailer", help="cross-cut multiple clips into a trailer")
    pt.add_argument("srcs", nargs="+")
    pt.add_argument("-o", "--out", required=True)
    pt.add_argument("--duration", type=float, default=0.5)
    pt.set_defaults(func=_cmd_trailer)

    pd = sub.add_parser("diff", help="diff two saved plans (exit 1 if they differ)")
    pd.add_argument("plan_a")
    pd.add_argument("plan_b")
    pd.set_defaults(func=_cmd_diff)

    pv = sub.add_parser("validate", help="validate a CR against a manifest")
    pv.add_argument("cr")
    pv.add_argument("--manifest", required=True)
    pv.set_defaults(func=_cmd_validate)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
