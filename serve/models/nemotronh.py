"""The Nemotron-H dialect: the release's ChatML template, a `<think>` block the generation prompt opens (written empty
with thinking off) and Qwen-form `<tool_call><function=...>` calls."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END


class Nemotronh(Qwen):
    name = "nemotronh"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "</think>"        # the answer follows the close directly
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    video_pad = ""
    video_marker = ""
    # chat_template.jinja: tools and several calls per turn, a thinking switch with no levels, a leading system turn,
    # and `truncate_history_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs):
        """The template's thinking switch has no levels, and it keeps earlier turns' thinking unless told to cut it."""
        out = dict(kwargs)
        out.pop("reasoning_effort", None)
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
