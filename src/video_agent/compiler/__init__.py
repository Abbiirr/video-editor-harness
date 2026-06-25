"""The compiler: validate a Change Request, then render it deterministically."""

from video_agent.compiler.ffmpeg_backend import build_ffmpeg_command, compile_filtergraph
from video_agent.compiler.timecode import parse_timecode
from video_agent.compiler.timeline import (
    build_timeline_command,
    compile_timeline,
    is_multiclip,
)
from video_agent.compiler.validate import (
    CompileError,
    ValidationResult,
    validate_change_request,
    validate_or_raise,
)

__all__ = [
    "CompileError",
    "ValidationResult",
    "parse_timecode",
    "validate_change_request",
    "validate_or_raise",
    "build_ffmpeg_command",
    "compile_filtergraph",
    "build_timeline_command",
    "compile_timeline",
    "is_multiclip",
]
