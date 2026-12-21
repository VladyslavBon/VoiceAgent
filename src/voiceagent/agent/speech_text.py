"""Text clean-up before TTS (an AgentSession `tts_text_transforms` entry).

gpt-oss writes typographic characters (non-breaking hyphens, narrow spaces) and runs of
dots ("......") that a TTS either reads out or turns into odd pauses. LiveKit's built-in
transforms cover markdown and emoji only, and its `replace()` matches fixed strings, so
variable-length runs need this small streaming filter.
"""

from collections.abc import AsyncIterable

from voiceagent.core.text import clean_for_speech


async def normalize_for_tts(text: AsyncIterable[str]) -> AsyncIterable[str]:
    """Streaming: trailing dots are held back until we know the run has ended."""
    pending = ""
    async for chunk in text:
        buf = clean_for_speech(pending + chunk)
        stripped = buf.rstrip(".")
        if stripped != buf:  # ends with dots: a longer run may continue in the next chunk
            pending = buf[len(stripped) :]
            buf = stripped
        else:
            pending = ""
        if buf:
            yield buf
    if pending:
        yield "."
