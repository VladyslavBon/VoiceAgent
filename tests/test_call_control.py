import asyncio
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import pytest
from livekit.agents import UserStateChangedEvent

from voiceagent.agent.call_control import STILL_THERE, CallController
from voiceagent.agent.turn_profiles import DEFAULT_PROFILE, PROFILES, get_profile


class _Handle:
    async def wait_for_playout(self) -> None:
        await asyncio.sleep(0)


class FakeSession:
    def __init__(self) -> None:
        self.handlers: dict[str, list[Callable[[Any], None]]] = defaultdict(list)
        self.replies: list[str] = []

    def on(self, name: str, fn: Callable[[Any], None]) -> None:
        self.handlers[name].append(fn)

    def emit(self, name: str, ev: Any) -> None:
        for fn in self.handlers[name]:
            fn(ev)

    def say(self, text: str, **_: Any) -> _Handle:
        self.replies.append(text)
        return _Handle()


def _state(new: str, old: str = "listening") -> UserStateChangedEvent:
    return UserStateChangedEvent(old_state=old, new_state=new)  # type: ignore[arg-type]


def _controller(**kw: Any) -> tuple[FakeSession, CallController, list[str], list[str]]:
    session = FakeSession()
    hung: list[str] = []
    reasons: list[str] = []

    async def hang_up() -> None:
        hung.append("hung")

    ctl = CallController(
        session,  # type: ignore[arg-type]
        hang_up=hang_up,
        on_end_reason=reasons.append,
        **kw,
    )
    ctl.start()
    return session, ctl, hung, reasons


async def test_single_away_event_reprompts_on_timer_then_hangs_up() -> None:
    # LiveKit emits "away" once; a caller who stays silent produces no further events.
    session, ctl, hung, reasons = _controller(max_away_prompts=2, reprompt_after_s=0.02)
    session.emit("user_state_changed", _state("away"))
    await asyncio.sleep(0.2)
    assert session.replies[:2] == [STILL_THERE, STILL_THERE]
    assert hung == ["hung"]
    assert reasons == ["user_silent"]
    await ctl.aclose()


async def test_caller_speaking_stops_the_away_loop() -> None:
    session, ctl, hung, _ = _controller(max_away_prompts=2, reprompt_after_s=0.2)
    session.emit("user_state_changed", _state("away"))
    await asyncio.sleep(0.05)
    session.emit("user_state_changed", _state("speaking", old="away"))
    await asyncio.sleep(0.4)
    assert session.replies == [STILL_THERE]
    assert hung == []
    await ctl.aclose()


async def test_max_duration_ends_call_once() -> None:
    _, ctl, hung, reasons = _controller(max_duration_s=0.01)
    await asyncio.sleep(0.05)
    await ctl.end_call("other")  # already ending: ignored
    assert hung == ["hung"]
    assert reasons == ["max_duration"]
    await ctl.aclose()


async def test_end_call_tool_path_blocks_other_endings() -> None:
    session, ctl, hung, reasons = _controller(max_away_prompts=0, reprompt_after_s=0.01)
    ctl.mark_ending("agent_end_call")
    session.emit("user_state_changed", _state("away"))
    await asyncio.sleep(0.05)
    assert hung == []  # EndCallTool deletes the room itself
    assert reasons == ["agent_end_call"]
    await ctl.aclose()


@pytest.mark.parametrize("name", list(PROFILES))
def test_profiles_are_plain_turn_handling_dicts(name: str) -> None:
    p = PROFILES[name]
    assert p.interruption["mode"] == "vad"  # "adaptive" is LiveKit Cloud only
    assert {"mode", "min_delay", "max_delay"} <= set(p.endpointing)


def test_unknown_profile_falls_back_to_default() -> None:
    assert get_profile("nope").name == DEFAULT_PROFILE
    assert get_profile(None).name == DEFAULT_PROFILE
