"""Turn-taking profiles: named bundles of LiveKit turn-handling settings.

A call picks its profile through job metadata ({"profile": "tuned"}), so one running
worker can A/B compare configurations on identical synthetic scenarios.

All knobs here are LiveKit Agents built-ins (TurnHandlingOptions, turn detectors,
BackgroundAudioPlayer); nothing custom. Notes on what needs LiveKit Cloud:
- interruption mode "adaptive" (ML backchannel detection) calls LiveKit Inference; on a
  self-hosted server it silently falls back to VAD, so profiles set "vad" explicitly.
- inference.TurnDetector "v1" is cloud; "v1-mini" runs locally (audio-based model).
"""

from dataclasses import dataclass, field
from typing import Any, Literal

TurnDetectorKind = Literal["vad", "stt", "text_en", "audio_mini"]


@dataclass(frozen=True)
class TurnProfile:
    name: str
    turn_detector: TurnDetectorKind
    endpointing: dict[str, Any]
    interruption: dict[str, Any]
    preemptive_generation: dict[str, Any] = field(default_factory=lambda: {"enabled": True})
    thinking_sound: bool = False

    def turn_handling(self) -> dict[str, Any]:
        return {
            "turn_detection": build_turn_detector(self.turn_detector),
            "endpointing": self.endpointing,
            "interruption": self.interruption,
            "preemptive_generation": self.preemptive_generation,
        }


def build_turn_detector(kind: TurnDetectorKind) -> Any:
    """Must be called inside the job: model-based detectors bind to the job's inference
    executor."""
    if kind in ("vad", "stt"):
        return kind
    if kind == "text_en":
        # Transformer over the transcript ("did the sentence end?"). Plugin is deprecated
        # in 1.9 in favour of inference.TurnDetector, kept here for comparison.
        from livekit.plugins.turn_detector.english import EnglishModel

        return EnglishModel()
    from livekit.agents import inference

    # Audio-based end-of-turn model, local "mini" variant (prosody, not only words).
    return inference.TurnDetector(version="v1-mini")


PROFILES: dict[str, TurnProfile] = {
    # What stage 1 shipped with: text EOU model + framework defaults.
    "baseline": TurnProfile(
        name="baseline",
        turn_detector="text_en",
        endpointing={"mode": "fixed", "min_delay": 0.5, "max_delay": 3.0},
        interruption={"mode": "vad"},
    ),
    # Silence only: fastest on clean speech, cuts people off on mid-sentence pauses.
    "vad": TurnProfile(
        name="vad",
        turn_detector="vad",
        endpointing={"mode": "fixed", "min_delay": 0.5, "max_delay": 3.0},
        interruption={"mode": "vad"},
    ),
    "tuned": TurnProfile(
        name="tuned",
        turn_detector="audio_mini",
        # Dynamic: learns this caller's pause length (EMA) between min and max.
        endpointing={"mode": "dynamic", "min_delay": 0.3, "max_delay": 2.5, "alpha": 0.85},
        interruption={
            "mode": "vad",
            "min_duration": 0.6,
            # Needs 2+ transcribed words: "uh-huh"/"yeah"/a cough does not stop the agent.
            "min_words": 2,
            "resume_false_interruption": True,
            "false_interruption_timeout": 1.5,
        },
        preemptive_generation={"enabled": True, "preemptive_tts": True},
        thinking_sound=True,
    ),
    # Same as tuned, but interruption is VAD-fast: any speech pauses the agent at once;
    # if no words follow within the timeout ("mhm", cough) LiveKit treats it as a false
    # interruption and resumes the reply. Trades a short hiccup for fast barge-in.
    "resume": TurnProfile(
        name="resume",
        turn_detector="audio_mini",
        endpointing={"mode": "dynamic", "min_delay": 0.3, "max_delay": 2.5, "alpha": 0.85},
        interruption={
            "mode": "vad",
            "min_duration": 0.3,
            "min_words": 0,
            "resume_false_interruption": True,
            "false_interruption_timeout": 1.0,
        },
        preemptive_generation={"enabled": True, "preemptive_tts": True},
        thinking_sound=True,
    ),
}

DEFAULT_PROFILE = "tuned"


def get_profile(name: str | None) -> TurnProfile:
    return PROFILES.get(name or DEFAULT_PROFILE, PROFILES[DEFAULT_PROFILE])
