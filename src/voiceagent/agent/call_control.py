"""Call lifecycle policy: silence handling, max duration, one place that ends the call.

LiveKit gives the signals (user_state "away" after `user_away_timeout`, EndCallTool for
LLM-initiated hang-ups); this module is the thin policy on top: how many "are you still
there?" prompts before hanging up, and a hard cap on call length. Every path that ends a
call goes through `end_call(reason)`, so the DB gets one precise end reason.
"""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from livekit.agents import AgentSession, UserStateChangedEvent

from voiceagent.core.logging import get_logger

log = get_logger("voiceagent.call_control")

# Spoken verbatim with session.say() (no LLM call), see prompts.GREETING.
STILL_THERE = "Are you still there?"
SILENCE_GOODBYE = "I can't hear you, so I'll end the call now. Feel free to call back anytime."
TIME_LIMIT_GOODBYE = (
    "I'm sorry, we've reached the time limit for this call. "
    "The front desk will follow up with you. Goodbye!"
)


class CallController:
    def __init__(
        self,
        session: AgentSession[Any],
        *,
        hang_up: Callable[[], Awaitable[Any]],
        on_end_reason: Callable[[str], None],
        max_away_prompts: int = 2,
        reprompt_after_s: float = 8.0,
        max_duration_s: float = 600.0,
    ) -> None:
        self._session = session
        self._hang_up = hang_up
        self._on_end_reason = on_end_reason
        self._max_away_prompts = max_away_prompts
        self._reprompt_after_s = reprompt_after_s
        self._max_duration_s = max_duration_s
        self._ending = False
        self._user_spoke = asyncio.Event()
        self._away_task: asyncio.Task[Any] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    def start(self) -> None:
        self._session.on("user_state_changed", self._on_user_state)
        self._spawn(self._duration_guard())

    def mark_ending(self, reason: str) -> None:
        """Called when someone else (EndCallTool) is already ending the call."""
        if not self._ending:
            self._ending = True
            self._on_end_reason(reason)

    async def end_call(self, reason: str, goodbye: str | None = None) -> None:
        if self._ending:
            return
        self.mark_ending(reason)
        log.info("ending_call", reason=reason)
        if goodbye:
            handle = self._session.say(goodbye, allow_interruptions=False)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(handle.wait_for_playout(), timeout=15)
        await self._hang_up()

    def _on_user_state(self, ev: UserStateChangedEvent) -> None:
        if ev.new_state == "speaking":
            self._user_spoke.set()
            return
        # LiveKit emits "away" once, on the transition. If the caller stays silent after
        # our prompt, the state never changes again, so re-prompting is timer-driven.
        loop_idle = self._away_task is None or self._away_task.done()
        if ev.new_state == "away" and not self._ending and loop_idle:
            self._away_task = asyncio.ensure_future(self._away_loop())
            self._tasks.add(self._away_task)

    async def _away_loop(self) -> None:
        for attempt in range(1, self._max_away_prompts + 1):
            if self._ending:
                return
            self._user_spoke.clear()
            log.info("user_away_prompt", attempt=attempt)
            handle = self._session.say(STILL_THERE)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(handle.wait_for_playout(), timeout=15)
            try:
                await asyncio.wait_for(self._user_spoke.wait(), self._reprompt_after_s)
                return  # caller is back; LiveKit will emit "away" again if needed
            except TimeoutError:
                continue
        await self.end_call("user_silent", SILENCE_GOODBYE)

    async def _duration_guard(self) -> None:
        await asyncio.sleep(self._max_duration_s)
        await self.end_call("max_duration", TIME_LIMIT_GOODBYE)

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task: asyncio.Task[Any] = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        for t in list(self._tasks):
            t.cancel()
