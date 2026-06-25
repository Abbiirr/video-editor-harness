"""Content-addressed, multi-step plan (PLAN_02 §5.2).

A long-running edit is a *list* of Change Requests, not one. Every CR is hashed
(sha256 of its canonical JSON) so the whole plan is auditable, diffable, and
resumable. The hash is byte-stable: keys sorted, aliases applied, nulls dropped.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass, field

from video_agent.schema import ChangeRequest, parse_change_request


def canonical_cr_json(cr: ChangeRequest) -> str:
    data = cr.model_dump(by_alias=True, exclude_none=True)
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def cr_hash(cr: ChangeRequest) -> str:
    return "sha256:" + hashlib.sha256(canonical_cr_json(cr).encode("utf-8")).hexdigest()


@dataclass
class Step:
    request: str
    cr: ChangeRequest
    cr_hash: str

    @classmethod
    def of(cls, request: str, cr: ChangeRequest) -> "Step":
        return cls(request=request, cr=cr, cr_hash=cr_hash(cr))

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        """Reconstruct a Step, verifying the stored hash matches the CR (tamper check)."""

        cr = parse_change_request(d["cr"])
        recomputed = cr_hash(cr)
        stored = d.get("cr_hash")
        if stored is not None and stored != recomputed:
            raise ValueError(
                f"plan integrity check failed: cr_hash {stored} does not match the "
                f"recomputed hash {recomputed} (the Change Request was altered)"
            )
        return cls(request=d.get("request", ""), cr=cr, cr_hash=recomputed)

    def to_dict(self) -> dict:
        return {
            "request": self.request,
            "cr_hash": self.cr_hash,
            "cr": self.cr.model_dump(by_alias=True, exclude_none=True),
        }


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)

    def add(self, step: Step) -> Step:
        self.steps.append(step)
        return step

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        return cls(steps=[Step.from_dict(s) for s in d.get("steps", [])])

    @property
    def plan_hash(self) -> str:
        h = hashlib.sha256()
        for s in self.steps:
            h.update(s.cr_hash.encode("utf-8"))
        return "sha256:" + h.hexdigest()

    def to_dict(self) -> dict:
        return {"plan_hash": self.plan_hash, "steps": [s.to_dict() for s in self.steps]}


def _plan_lines(plan: Plan) -> list[str]:
    """One readable line per step header and per op (canonical, sorted keys)."""

    lines: list[str] = []
    for i, s in enumerate(plan.steps):
        lines.append(f"step {i}: {s.request}")
        for op in s.cr.ops:
            lines.append(
                "  " + json.dumps(op.model_dump(by_alias=True, exclude_none=True), sort_keys=True)
            )
    return lines


def diff_plans(a: Plan, b: Plan, *, label_a: str = "plan_a", label_b: str = "plan_b") -> list[str]:
    """A unified, human-readable diff of two plans (empty list if identical)."""

    if a.plan_hash == b.plan_hash:
        return []
    return list(
        difflib.unified_diff(_plan_lines(a), _plan_lines(b), label_a, label_b, lineterm="")
    )
