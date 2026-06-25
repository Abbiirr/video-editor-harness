# video-agent — agent notes

A standalone, self-contained agentic video editing agent. **It does not modify or
import the `autocode` harness** — keep it that way so the harness stays stable and
benchmarkable.

## Invariants (don't break these)

- **Proposer/compiler split.** The LLM only authors typed Change Request JSON. All
  authorization (bounds, references, sensitivity, no shell/path/command fields)
  lives in `compiler/validate.py`. Never let a planner reach FFmpeg without
  `validate_or_raise`.
- **Determinism.** `build_ffmpeg_command` is `-bitexact` + pinned. Re-render must
  stay frame-identical (`test_rerender_is_frame_identical`). If you touch codegen,
  keep `_num()` byte-stable and re-run that test.
- **Closed op grammar.** Every op model is `extra="forbid"`. Adding an op = add a
  pydantic model + a compiler branch + a validator branch + a test.
- **TDD.** Write the failing test first (see `tests/`). The compiler and codegen
  are correctness-critical.

## Commands

```sh
uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q          # full suite; ffmpeg tests self-skip if absent
.venv/bin/ruff check src/ tests/
```

## Build/validate/measure loop (suite convention)

After changes here, the suite-level gates still apply: the `autocode` harness must
stay stable and `harness-tester` must still validate. Because this component is
isolated, that's satisfied by *not touching* `autocode/` or `harness-tester/`.
