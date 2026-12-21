"""Local Piper TTS as a LiveKit Agents TTS plugin.

Piper is synchronous ONNX inference on CPU, so synthesis runs in a worker thread and
audio is handed to the event loop chunk by chunk (Piper yields one chunk per sentence):
the first sentence starts playing while the rest is still being synthesized.

The model is loaded once per process and shared between sessions (it is read-only).
"""

import asyncio
import threading
from functools import cache
from pathlib import Path

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions, APIError, tts, utils
from piper_tts import PiperVoice, SynthesisConfig


@cache
def _load_voice(model_path: str) -> PiperVoice:
    return PiperVoice.load(model_path)


class PiperTTS(tts.TTS):
    def __init__(
        self,
        model_path: str | Path,
        *,
        length_scale: float | None = None,  # >1 slower speech, <1 faster
        noise_scale: float | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Piper voice not found: {path}. Download it with "
                f"`uv run python -m piper_tts.download_voices --download-dir {path.parent} "
                f"{path.stem}`"
            )
        self._voice = _load_voice(str(path))
        self._syn_config = SynthesisConfig(length_scale=length_scale, noise_scale=noise_scale)
        self._model_name = path.stem
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=self._voice.config.sample_rate,
            num_channels=1,
        )

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "piper"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _PiperStream(tts=self, input_text=text, conn_options=conn_options)


class _PiperStream(tts.ChunkedStream):
    def __init__(self, *, tts: PiperTTS, input_text: str, conn_options: APIConnectOptions):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._piper = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._piper.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        cancelled = threading.Event()  # lets an interrupted turn stop the thread early

        def produce() -> None:
            try:
                for chunk in self._piper._voice.synthesize(
                    self._input_text, syn_config=self._piper._syn_config
                ):
                    if cancelled.is_set():
                        return
                    loop.call_soon_threadsafe(queue.put_nowait, chunk.audio_int16_bytes)
            except BaseException as e:
                loop.call_soon_threadsafe(queue.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = loop.run_in_executor(None, produce)
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, BaseException):
                    raise APIError(f"piper synthesis failed: {item}", retryable=False) from item
                output_emitter.push(item)
            output_emitter.flush()
        finally:
            cancelled.set()
            await worker
