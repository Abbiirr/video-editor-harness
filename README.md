# video-agent

An **agentic, auditable, deterministic video editing agent**.

It edits *any* user-supplied video (interviews, lectures, vlogs, talking heads,
b-roll) by the **proposer/compiler** pattern: a (possibly LLM) planner *proposes*
a typed JSON **Change Request**; a non-LLM **compiler** validates it against a
closed op grammar and renders it deterministically with FFmpeg. The model never
touches raw pixels and never touches a shell.

A real render — a `caption` op composited over a source by the FFmpeg backend
(`video-agent edit in.mp4 "add a caption" -o out.mp4`):

![video-agent — a rendered caption overlay](docs/screenshots/demo.png)

This is a **standalone component** — it does not modify or depend on the
`autocode` coding harness. PLAN_02 §7.3 makes the agent runtime *pluggable*
(Claude, GPT-4o, local Qwen, or the built-in heuristic planner); they all speak
the same Change Request JSON.

## Three trust domains (PLAN_02 §Appendix B)

```
 ┌─────────────┐     text-first      ┌────────────┐   typed CR    ┌──────────┐
 │ Perception  │ ─ Evidence Manifest→│  Planning  │ ──── JSON ───→│ Compiler │→ FFmpeg
 │ (ffprobe,   │   (no raw pixels)   │ (proposer; │   (untrusted) │ (validate│   render
 │  silence,   │                     │  pluggable)│               │ + codegen)│  (deterministic)
 │  scenes)    │                     └────────────┘               └──────────┘
 └─────────────┘
```

The planner only ever sees a **text Bundle** (`build_bundle`). The compiler is the
authorization barrier: it enforces every invariant in PLAN_02 §5 (bounds, clip
references, sensitivity label ≤ source, no shell/path/command fields) *before*
anything renders.

## Quickstart

```sh
uv venv && uv pip install -e ".[dev]"     # ffmpeg + ffprobe must be on PATH

video-agent templates                      # list named intent templates
video-agent perceive interview.mp4         # build + print the Evidence Bundle
video-agent edit interview.mp4 "cut me a vertical tiktok short" -o short.mp4
video-agent edit lecture.mov "polish this lecture for youtube" -o out.mp4 --planner llm
video-agent highlights talk.mp4 -k 5 --length 60 --outdir clips/   # pull best vertical shorts
video-agent trailer shotA.mp4 shotB.mp4 shotC.mp4 -o trailer.mp4   # cross-cut clips into a trailer
video-agent edit lecture.mov "tighten this" -o out.mp4 --save plan.json   # save the audit record
video-agent replay plan.json lecture.mov -o out2.mp4   # byte-identical re-render (integrity-checked)
video-agent diff plan_a.json plan_b.json               # unified diff of two edit plans (exit 1 if differ)
```

Every `edit` prints an **auditable plan**: each step carries the content-addressed
`cr_hash` and the full Change Request, so the whole edit is diffable and replayable.

## The op grammar (the agent's entire API surface)

Closed, fully typed, `extra="forbid"` (so no `shell`/`path`/`command` can be
smuggled in): `cut`, `trim`, `remove_segments`, `speed`, `crop`, `zoom`, `pan`,
`caption`, `callout`, `overlay`, `color`, `transition`, `broll`, `music_duck`,
`normalize_audio`, `chapter`, `jcut`, `lcut`.

The single-source FFmpeg backend fully *renders* the structural ops
(`trim`/`cut`, `remove_segments`, `speed`, `crop`, `caption`, `color`, `overlay`,
`pan`/`zoom`, `normalize_audio`). `remove_segments` is the silence/dead-air
remover: it drops the listed spans with `select`/`aselect` and re-times the
remainder (`polish_lecture_for_youtube` / `tighten` populate it from detected
silences — leading, trailing, *and* interior). `chapter` ops are written as real
FFMETADATA chapter markers (YouTube/podcast navigation) into the output container.
A `caption` with `style: "word-by-word"` and per-word timings renders a progressive
karaoke-style reveal (one `drawtext` layer per word, time-gated).

Cross-clip `transition` chains render through the **timeline compiler**
(`compiler/timeline.py`): N clips, each normalised to a common
timebase/fps/format/size, joined by an `xfade`/`acrossfade` chain with cumulative
offsets. `make_me_a_trailer` and `video-agent trailer a b c -o out.mp4` cross-cut
multiple clips this way. `EditSession` auto-routes multi-clip CRs to this path.
A transition chain must be connected (`c0→c1→c2…`) or it is rejected with a clear message.

`broll` with a local `source` renders through the same timeline compiler as a
time-gated top-layer `overlay`; a source-less `broll` stays a parse-only "find me
an asset" stub. `music_duck` renders as a `sidechaincompress` keyed on the voice
branch (the music is attenuated while speech is present). `jcut`/`lcut` lead/trail
the audio relative to the picture via `adelay`.

## Determinism & audit (PLAN_02 §8.2)

- The filtergraph string is byte-stable (pinned float formatting).
- The render is `-bitexact`, metadata-stripped, with pinned encoder/pix_fmt.
- Re-rendering the same CR over the same source is **frame-identical**
  (`tests/test_render_e2e.py::test_rerender_is_frame_identical` proves it via
  decoded-frame MD5s).
- Every CR and every plan is `sha256` content-addressed.
- A saved plan (`edit --save plan.json`) is **replayable** (`replay plan.json src -o out`)
  to a byte-identical render, **diffable** (`diff a.json b.json` → unified diff), and
  `Plan.from_dict` **verifies each step's `cr_hash`** against its CR — a tampered audit
  record is refused, not silently re-rendered.

## Pluggable runtime

`HeuristicPlanner` (default) routes a request to a named template deterministically
— no API key, fully air-gapped, fully testable. `LLMPlanner(complete=...)` wraps
*any* OpenAI-compatible completion callable; whatever JSON it returns is parsed
through the same schema gate, so an untrusted model cannot widen the attack surface.

## Honest limits (MVP)

- Highlight extraction (`highlights` / `clip_highlights_for_shorts`) scores windows
  by **acoustic speech density** (fraction of non-silence), not semantics — honest
  heuristic; true "best moment" detection needs ASR + an LLM over the transcript.
- No generative b-roll / voice clone (that's a separate model stack); `broll`
  renders an operator-supplied local asset as an overlay, but never sources one.
- The cloud planner (`--planner llm`) ships the project Bundle off-box, so it is
  deny-by-default: it needs an explicit egress approval (`VIDEO_AGENT_ALLOW_EGRESS=1`
  or an interactive confirm). Untrusted transcript/OCR text is fenced and
  PII-redacted before egress.
- Trailer cross-cutting works across multiple *input files*; cross-cutting windows
  of a *single* source into a trailer is not wired yet.
- Heavy perception (faces/objects/ASR/music) degrades gracefully — those manifest
  fields stay empty unless populated by an external pass.

## Layout

```
src/video_agent/
  schema/        Change Request + Evidence Manifest (pydantic, published JSON Schema)
  perception/    ffprobe / silencedetect / scene detection → Evidence Manifest
  compiler/      validate.py (the authorization barrier) + ffmpeg_backend.py (codegen)
  templates/     named intent templates (pre-validated CR skeletons)
  agent/         bundle, content-addressed plan, planners, EditSession loop
  cli.py         the video-agent command
```

Run the tests: `uv run pytest` (or `.venv/bin/python -m pytest`). The ffmpeg-backed
tests self-skip when ffmpeg is absent. Current: **142 passed, 1 skipped**.

## License

[MIT](LICENSE) © Abbiirr.
