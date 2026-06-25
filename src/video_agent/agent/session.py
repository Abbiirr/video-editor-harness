"""EditSession — the managed multi-step agent loop (PLAN_02 §5.2, §7.2).

State machine:  perceive → propose CR → validate → (render/preview) → approve.
Each ``propose`` appends a content-addressed Step to the Plan; each ``render``
realises a Step deterministically with FFmpeg. The loop is runtime-agnostic: any
``Planner`` (heuristic, LLM, or your own) drops in.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Optional, Union

from video_agent.agent.bundle import build_bundle
from video_agent.agent.plan import Plan, Step
from video_agent.agent.planner import HeuristicPlanner, Planner
from video_agent.compiler import validate_or_raise
from video_agent.compiler.ffmpeg_backend import build_ffmpeg_command, chapters_ffmetadata
from video_agent.compiler.timeline import (
    build_broll_command,
    build_timeline_command,
    compile_broll_overlay,
    compile_timeline,
    has_broll_overlay,
    is_multiclip,
)
from video_agent.perception import build_manifest
from video_agent.schema import EvidenceManifest


class EditSession:
    def __init__(
        self,
        source: Union[str, list[str]],
        *,
        planner: Optional[Planner] = None,
        manifest: Optional[EvidenceManifest] = None,
    ):
        self.sources: list[str] = [source] if isinstance(source, str) else list(source)
        self.source = self.sources[0]
        # Map the basename a clip references back to its real path for rendering.
        self._path_for = {os.path.basename(p): p for p in self.sources}
        self.planner: Planner = planner or HeuristicPlanner()
        self._manifest = manifest
        self.plan = Plan()

    # --- perceive ---------------------------------------------------------
    @property
    def manifest(self) -> EvidenceManifest:
        if self._manifest is None:
            spec: Union[str, list[str]] = self.sources if len(self.sources) > 1 else self.source
            self._manifest = build_manifest(spec)
        return self._manifest

    def bundle(self) -> str:
        return build_bundle(self.manifest)

    # --- propose + validate ----------------------------------------------
    def propose(self, request: str) -> Step:
        cr = self.planner.propose(request, self.manifest)
        validate_or_raise(cr, self.manifest)  # compiler authorizes
        return self.plan.add(Step.of(request, cr))

    # --- render (preview / approve) --------------------------------------
    def render(self, step: Step, out_path: str, *, crf: int = 18, preset: str = "medium") -> str:
        meta_path: Optional[str] = None
        try:
            if is_multiclip(step.cr):
                tr = compile_timeline(step.cr, self.manifest)
                real = [self._path_for.get(logical, logical) for logical in tr.inputs]
                argv = build_timeline_command(
                    step.cr, self.manifest, real, out_path, crf=crf, preset=preset
                )
            elif has_broll_overlay(step.cr):
                tr = compile_broll_overlay(step.cr, self.manifest)
                # Map the base source by basename; broll asset paths are literal.
                real = [self._path_for.get(logical, logical) for logical in tr.inputs]
                argv = build_broll_command(
                    step.cr, self.manifest, out_path, sources=real, crf=crf, preset=preset
                )
            else:
                meta = chapters_ffmetadata(step.cr, self.manifest.duration_s)
                if meta is not None:
                    fd, meta_path = tempfile.mkstemp(suffix=".ffmeta", text=True)
                    with os.fdopen(fd, "w") as fh:
                        fh.write(meta)
                argv = build_ffmpeg_command(
                    step.cr, self.manifest, self.source, out_path,
                    crf=crf, preset=preset, chapters_meta_path=meta_path,
                )
            proc = subprocess.run(argv, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg render failed:\n{proc.stderr[-2000:]}")
            return out_path
        finally:
            if meta_path is not None and os.path.exists(meta_path):
                os.remove(meta_path)

    def edit(self, request: str, out_path: str, **render_kw) -> Step:
        """One-shot convenience: perceive (lazy) → propose → validate → render."""

        step = self.propose(request)
        self.render(step, out_path, **render_kw)
        return step
