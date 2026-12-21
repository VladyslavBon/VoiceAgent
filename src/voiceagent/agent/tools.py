"""Agent tools. Shared by the worker and the offline LLM bench, so the bench measures
exactly the tool definitions the live agent gets."""

from collections.abc import Awaitable, Callable

from livekit.agents.beta.tools import EndCallTool
from livekit.agents.llm import Toolset

END_CALL_EXTRA = (
    "Call it in the same turn when the caller says goodbye (e.g. 'bye', 'that's all', "
    "'thanks, bye') or confirms they need nothing else. Never call it for anything else: "
    "not for questions you can't answer, not for rude or odd requests."
)

# Strong models say goodbye in the same turn they call the tool; small models often call
# it silently. This covers both without a double goodbye.
END_CALL_REPLY = "If you have not said goodbye yet, say one short goodbye. Otherwise say nothing."


def make_end_call_tool(
    on_tool_called: Callable[[Toolset.ToolCalledEvent], Awaitable[None]] | None = None,
) -> EndCallTool:
    return EndCallTool(
        extra_description=END_CALL_EXTRA,
        end_instructions=END_CALL_REPLY,
        ignore_on_enter=True,  # can't hang up while greeting
        on_tool_called=on_tool_called,
    )
