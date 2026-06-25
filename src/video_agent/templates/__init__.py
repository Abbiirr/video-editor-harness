"""Named intent templates."""

from video_agent.templates.highlights import (
    Highlight,
    clip_highlights_for_shorts,
    highlight_plan,
    score_highlights,
)
from video_agent.templates.intents import (
    TEMPLATES,
    clip_for_shorts,
    interview_to_article,
    list_templates,
    livestream_vod_to_chapters,
    make_me_a_trailer,
    polish_lecture_for_youtube,
    quick_caption,
    tighten,
)

# Register the single-CR highlight template in the named-intent registry.
TEMPLATES["clip_highlights_for_shorts"] = clip_highlights_for_shorts

__all__ = [
    "TEMPLATES",
    "Highlight",
    "clip_for_shorts",
    "clip_highlights_for_shorts",
    "highlight_plan",
    "interview_to_article",
    "list_templates",
    "livestream_vod_to_chapters",
    "make_me_a_trailer",
    "polish_lecture_for_youtube",
    "quick_caption",
    "score_highlights",
    "tighten",
]
