"""Turn-taking eval: scripted voice scenarios × turn profiles → metrics table.

Each scenario is a separate real call through LiveKit (synthetic caller voiced by Piper).
Timing is measured on what the caller actually *hears*: the energy of the agent's voice
track ("roomio_audio"; the "background_audio" thinking-sound track is ignored). The agent
state attribute is not enough: on barge-in LiveKit first *pauses* audio while the state
stays "speaking" until the interruption is confirmed.

    uv run python scripts/turn_eval.py                     # all profiles, 1 run each
    uv run python scripts/turn_eval.py tuned baseline -n 2 # chosen profiles, 2 runs

Scenarios and what "good" means:
  happy_path   books, gives name, says bye    -> low latency, agent hangs up (end_call)
  pause        "I'd like to book… <1.2 s> …a haircut on Friday"
                                              -> agent waits instead of jumping in
  backchannel  "mhm" while the agent talks   -> agent keeps talking
  barge_in     real correction mid-reply      -> agent stops fast and answers it
  silence      caller says nothing            -> "still there?" ×2, then hangs up
"""

import argparse
import asyncio
import itertools
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from livekit import rtc
from synthetic_call import API, Caller, agent_state, synth, wait_state

from voiceagent.agent.tts_piper import PiperTTS
from voiceagent.agent.turn_profiles import PROFILES
from voiceagent.core.config import get_settings

PHRASES = {
    "book": "Hi, I'd like to book a haircut for tomorrow afternoon.",
    "name_bye": "My name is John. That's all, thanks, bye.",
    "pause_1": "I'd like to book",
    "pause_2": "a haircut on Friday morning.",
    "explain": "Can you explain how booking works and what I should bring with me?",
    "mhm": "Mhm.",
    "barge": "Sorry, actually, can we do Saturday instead?",
}


class StateTimeline:
    """Samples the agent's lk.agent.state and records (t, state) transitions."""

    def __init__(self, room: rtc.Room) -> None:
        self.room = room
        self.changes: list[tuple[float, str]] = []

    async def run(self) -> None:
        last = None
        while True:
            st = agent_state(self.room)
            if st != last and st is not None:
                self.changes.append((time.monotonic(), st))
                last = st
            await asyncio.sleep(0.02)

    def states_between(self, t0: float, t1: float) -> set[str]:
        current = None
        seen: set[str] = set()
        for t, st in self.changes:
            if t <= t0:
                current = st
            elif t <= t1:
                seen.add(st)
        if current:
            seen.add(current)
        return seen

    def first_after(self, t0: float, predicate: Callable[[str], bool]) -> float | None:
        for t, st in self.changes:
            if t > t0 and predicate(st):
                return t
        return None


class AgentVoice:
    """Tracks when the agent's voice is audible (20 ms RMS, 250 ms hang-over)."""

    VOICE_TRACK = "roomio_audio"
    RMS_THRESHOLD = 300.0  # int16 scale; Piper speech is in the thousands
    HANGOVER_S = 0.25

    def __init__(self, room: rtc.Room) -> None:
        self.audible_since: float | None = None
        self.last_loud = 0.0
        self.segments: list[tuple[float, float]] = []  # closed (start, end) spans
        self._tasks: list[asyncio.Task[None]] = []
        room.on("track_subscribed", self._on_track)

    def _on_track(self, track: rtc.Track, pub: rtc.RemoteTrackPublication, *_: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO and pub.name == self.VOICE_TRACK:
            self._tasks.append(asyncio.create_task(self._consume(track)))

    async def _consume(self, track: rtc.Track) -> None:
        async for ev in rtc.AudioStream(track):
            now = time.monotonic()
            pcm = np.frombuffer(ev.frame.data, dtype=np.int16).astype(np.float32)
            loud = pcm.size > 0 and float(np.sqrt(np.mean(pcm**2))) > self.RMS_THRESHOLD
            if loud:
                self.last_loud = now
                if self.audible_since is None:
                    self.audible_since = now
            elif self.audible_since is not None and now - self.last_loud > self.HANGOVER_S:
                self.segments.append((self.audible_since, self.last_loud))
                self.audible_since = None

    def spans(self) -> list[tuple[float, float]]:
        open_span = [(self.audible_since, self.last_loud)] if self.audible_since else []
        return self.segments + open_span

    def audible_between(self, t0: float, t1: float) -> bool:
        return any(s < t1 and e > t0 for s, e in self.spans())

    def silent_from(self, t0: float) -> float:
        """When the agent's voice stops, given it may be speaking at t0."""
        for start, end in self.spans():
            if start <= t0 <= end + self.HANGOVER_S:
                return max(end, t0)
        return t0  # not audible at t0

    def gap_within(self, t0: float, t1: float, min_gap_s: float) -> bool:
        """Was there a silence of >= min_gap_s that started in [t0, t1] and was followed
        by more speech (i.e. a pause-then-resume, not the natural end of the reply)?"""
        sp = self.spans()
        return any(
            t0 <= a_end <= t1 and b_start - a_end >= min_gap_s
            for (_, a_end), (b_start, _) in itertools.pairwise(sp)
        )

    def close(self) -> None:
        for t in self._tasks:
            t.cancel()


@dataclass
class Ctx:
    room: rtc.Room
    caller: Caller
    timeline: StateTimeline
    voice: AgentVoice
    audio: dict[str, np.ndarray]
    notes: dict[str, Any] = field(default_factory=dict)

    async def say_and_wait(self, key: str) -> float:
        start = time.monotonic()
        await asyncio.sleep(self.caller.say(self.audio[key]))
        return start

    async def agent_done(self, within_s: float = 30) -> None:
        await wait_state(self.room, {"speaking"}, within_s=20)
        await wait_state(self.room, {"listening"}, within_s=within_s)


# --- scenarios ---------------------------------------------------------------------------
async def happy_path(c: Ctx) -> None:
    await c.say_and_wait("book")
    await c.agent_done()
    await c.say_and_wait("name_bye")
    await asyncio.sleep(8)  # agent says goodbye and should hang up by itself


async def pause(c: Ctx) -> None:
    await c.say_and_wait("pause_1")
    gap_start = time.monotonic()
    await asyncio.sleep(1.2)
    await c.say_and_wait("pause_2")
    part2_end = time.monotonic()
    # Did the caller hear the agent start answering the half-sentence (in the pause or
    # over the second half)?
    c.notes["cut_in_on_pause"] = c.voice.audible_between(gap_start, part2_end)
    await c.agent_done()


async def backchannel(c: Ctx) -> None:
    await c.say_and_wait("explain")
    await wait_state(c.room, {"speaking"}, within_s=20)
    await asyncio.sleep(1.0)
    t = await c.say_and_wait("mhm")
    await c.agent_done()
    # The agent should talk straight through a "mhm". A >=0.5 s hole right after it means
    # LiveKit paused the reply (false-interruption handling) and resumed it.
    c.notes["paused_on_mhm"] = c.voice.gap_within(t, t + 1.5, min_gap_s=0.5)


async def barge_in(c: Ctx) -> None:
    await c.say_and_wait("explain")
    await wait_state(c.room, {"speaking"}, within_s=20)
    await asyncio.sleep(0.8)
    if not c.voice.audible_between(time.monotonic() - 0.1, time.monotonic()):
        c.notes["barge_stop_ms"] = None  # agent reply too short to barge into
        await c.agent_done()
        return
    t = time.monotonic()
    c.caller.say(c.audio["barge"])
    await asyncio.sleep(4)
    # Time from the caller starting to talk until the agent's voice actually stops.
    c.notes["barge_stop_ms"] = round((c.voice.silent_from(t) - t) * 1000)
    await c.agent_done()


async def silence(c: Ctx) -> None:
    t = time.monotonic()
    gone = asyncio.Event()
    c.room.on("disconnected", lambda *_: gone.set())
    try:
        await asyncio.wait_for(gone.wait(), timeout=60)
        c.notes["hung_up_after_s"] = round(time.monotonic() - t, 1)
    except TimeoutError:
        c.notes["hung_up_after_s"] = None


SCENARIOS: dict[str, Callable[[Ctx], Awaitable[None]]] = {
    "happy_path": happy_path,
    "pause": pause,
    "backchannel": backchannel,
    "barge_in": barge_in,
    "silence": silence,
}


# --- runner ------------------------------------------------------------------------------
async def run_one(
    http: httpx.AsyncClient,
    audio: dict[str, np.ndarray],
    sr: int,
    profile: str,
    name: str,
    llm: str,
) -> dict[str, Any]:
    params = {"profile": profile, "llm": llm}
    r = (await http.post("/web-calls", params=params)).raise_for_status().json()
    room = rtc.Room()
    voice = AgentVoice(room)  # before connect: catch the agent track subscription
    await room.connect(r["livekit_url"], r["token"])
    caller = Caller(sr)
    track = rtc.LocalAudioTrack.create_audio_track("mic", caller.source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    timeline = StateTimeline(room)
    tasks = [asyncio.create_task(caller.pump()), asyncio.create_task(timeline.run())]
    ctx = Ctx(room, caller, timeline, voice, audio)
    try:
        await ctx.agent_done()  # greeting
        await SCENARIOS[name](ctx)
    finally:
        for t in tasks:
            t.cancel()
        voice.close()
        if room.isconnected():
            await room.disconnect()
    await asyncio.sleep(3)  # recorder flush
    call = (await http.get(f"/calls/{r['call_id']}")).json()
    lat = [t["response_latency_ms"] for t in call["turns"] if t["response_latency_ms"]]
    return {
        "profile": profile,
        "scenario": name,
        "call_id": r["call_id"],
        "end_reason": call["end_reason"],
        "latency_ms": round(statistics.mean(lat)) if lat else None,
        "agent_interrupted": sum(t["interrupted"] for t in call["turns"]),
        "false_interruptions": sum(
            1 for e in call["events"] if e["type"] == "interruption" and e["payload"].get("false")
        ),
        # Provider errors/failovers (e.g. free-tier 429s): rows with these are not a clean
        # measurement of the turn-taking profile.
        "provider_errors": sum(
            1 for e in call["events"] if e["type"] in ("error", "provider_fallback")
        ),
        **ctx.notes,
    }


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "YES" if v else "no"
    return str(v)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="*", default=list(PROFILES))
    ap.add_argument("-n", "--runs", type=int, default=1)
    ap.add_argument("-s", "--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument(
        "--llm",
        default="openrouter",
        help="LLM chain for the eval calls",
    )
    ap.add_argument(
        "--gap", type=float, default=3.0, help="seconds between calls (raise for cloud LLMs)"
    )
    args = ap.parse_args()

    tts = PiperTTS(get_settings().piper_model_path)
    audio = {k: await synth(tts, v) for k, v in PHRASES.items()}

    rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(base_url=API, timeout=15) as http:
        for name in args.scenarios:
            for profile in args.profiles:
                for i in range(args.runs):
                    if rows:
                        await asyncio.sleep(args.gap)
                    print(f"… {name:<12} {profile:<9} run {i + 1}", flush=True)
                    try:
                        rows.append(
                            await run_one(http, audio, tts.sample_rate, profile, name, args.llm)
                        )
                    except Exception as e:  # keep the batch going
                        rows.append({"profile": profile, "scenario": name, "error": repr(e)})

    cols = [
        "scenario", "profile", "latency_ms", "provider_errors", "end_reason", "agent_interrupted",
        "false_interruptions", "cut_in_on_pause", "paused_on_mhm",
        "barge_stop_ms", "hung_up_after_s", "error",
    ]  # fmt: skip
    cols = [c for c in cols if any(c in r for r in rows)]
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")


if __name__ == "__main__":
    asyncio.run(main())
