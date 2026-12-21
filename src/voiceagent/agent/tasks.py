"""LiveKit workflow tasks, hardened for our providers.

Found live (Gemini, voice mode): when GetPhoneNumberTask is started from inside a tool
after GetNameTask, its chat context begins with two orphaned function-call items, before
even the system message. Gemini rejects every such request ("function call turn comes
immediately after a user turn or after a function response turn"), so the task never
speaks. OpenAI-compatible providers (Groq) accept it, which hid the bug.

Fix at the LiveKit hook meant for this, llm_node: drop leading function items before each
request. Function calls that are not preceded by a turn have no context to belong to.
"""

from collections.abc import AsyncIterable
from typing import Any

from livekit.agents import Agent, ModelSettings, llm
from livekit.agents.beta.workflows import GetNameTask, GetPhoneNumberTask

_FUNCTION_ITEMS = ("function_call", "function_call_output")


def drop_leading_function_items(chat_ctx: llm.ChatContext) -> llm.ChatContext:
    items = list(chat_ctx.items)
    first_turn = next(
        (i for i, item in enumerate(items) if item.type not in _FUNCTION_ITEMS), len(items)
    )
    if first_turn == 0:
        return chat_ctx
    ctx = chat_ctx.copy()
    ctx.items[:] = items[first_turn:]
    return ctx


class _SafeContextMixin:
    def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterable[Any]:
        return Agent.default.llm_node(
            self,  # type: ignore[arg-type]
            drop_leading_function_items(chat_ctx),
            tools,
            model_settings,
        )


class NameTask(_SafeContextMixin, GetNameTask):
    pass


class PhoneNumberTask(_SafeContextMixin, GetPhoneNumberTask):
    pass
