"""Reference CPU speech models and a replaceable streaming text endpoint."""

import json
from collections.abc import AsyncGenerator, Sequence
from functools import partial
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .cascade import Message


def is_deepseek_url(base_url: str) -> bool:
    endpoint = urlsplit(base_url)
    return endpoint.scheme == "https" and endpoint.hostname == "api.deepseek.com"


def _require_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Model file is missing: {path}")
    return str(path)


class ZipformerASR:
    def __init__(self, directory: Path, input_rate: int, threads: int = 2) -> None:
        import numpy as np
        import sherpa_onnx
        import soxr

        self._np = np
        self._resampler = (None if input_rate == 16_000 else
                           soxr.ResampleStream(input_rate, 16_000, 1, dtype="float32", quality="LQ"))
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=_require_file(directory / "tokens.txt"),
            encoder=_require_file(directory / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=_require_file(directory / "decoder-epoch-99-avg-1.onnx"),
            joiner=_require_file(directory / "joiner-epoch-99-avg-1.int8.onnx"),
            num_threads=threads,
            sample_rate=16_000,
            feature_dim=80,
            enable_endpoint_detection=False,
            provider="cpu",
        )
        self._stream = None

    def start(self) -> None:
        self._stream = self._recognizer.create_stream()
        if self._resampler is not None:
            self._resampler.clear()

    def accept(self, pcm: bytes) -> str:
        samples = self._np.frombuffer(pcm, dtype="<i2").astype(self._np.float32) / 32768
        if self._resampler is not None:
            samples = self._resampler.resample_chunk(samples)
        if samples.size:
            self._stream.accept_waveform(16_000, samples)
        return self._decode()

    def finish(self) -> str:
        if self._resampler is not None:
            tail = self._resampler.resample_chunk(self._np.empty(0, dtype="float32"), last=True)
            if tail.size:
                self._stream.accept_waveform(16_000, tail)
        self._stream.accept_waveform(16_000, self._np.zeros(10_560, dtype="float32"))
        self._stream.input_finished()
        text = self._decode()
        self._stream = None
        return text

    def _decode(self) -> str:
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return self._recognizer.get_result(self._stream).strip()


class VitsSpeech:
    def __init__(self, directory: Path, output_rate: int, threads: int = 2, speaker: int = 0) -> None:
        import numpy as np
        import sherpa_onnx
        import soxr

        self._np = np
        self._soxr = soxr
        self._rate = output_rate
        self._speaker = speaker
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=_require_file(directory / "model.onnx"),
            lexicon=_require_file(directory / "lexicon.txt"),
            tokens=_require_file(directory / "tokens.txt"),
        )
        rules = [str(directory / name) for name in ("phone.fst", "date.fst", "number.fst")
                 if (directory / name).is_file()]
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=threads, provider="cpu"),
            rule_fsts=",".join(rules),
        )
        if not config.validate():
            raise ValueError(f"Invalid VITS model configuration: {directory}")
        self._tts = sherpa_onnx.OfflineTts(config)
        if not 0 <= speaker < self._tts.num_speakers:
            raise ValueError(f"Speaker must be between 0 and {self._tts.num_speakers - 1}.")

    def synthesize(self, text: str) -> bytes:
        audio = self._tts.generate(text, sid=self._speaker, speed=1.0)
        samples = self._np.asarray(audio.samples, dtype="float32")
        if not len(samples):
            raise RuntimeError("TTS produced empty audio.")
        if audio.sample_rate != self._rate:
            samples = self._soxr.resample(samples, audio.sample_rate, self._rate)
        return self._np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class _OfflinePcmASR:
    """Buffer a VAD-delimited turn and detach it for offline decoding."""

    def __init__(self, recognizer, input_rate: int) -> None:
        import numpy as np
        import soxr

        self._np = np
        self._soxr = soxr
        self._input_rate = input_rate
        self._recognizer = recognizer
        self._pcm = bytearray()
        self._lock = Lock()

    def start(self) -> None:
        self._pcm.clear()

    def accept(self, pcm: bytes) -> str:
        self._pcm.extend(pcm)
        return ""

    def _take_audio(self) -> bytearray:
        pcm, self._pcm = self._pcm, bytearray()
        return pcm

    def finish(self) -> str:
        return self._decode(self._take_audio())

    def finish_job(self):
        # Detach the current turn before the worker starts. A new turn can begin immediately.
        return partial(self._decode, self._take_audio())

    def _decode(self, pcm: bytearray) -> str:
        if not pcm:
            return ""
        samples = self._np.frombuffer(pcm, dtype="<i2").astype(self._np.float32) / 32768
        if self._input_rate != 16_000:
            samples = self._soxr.resample(samples, self._input_rate, 16_000)
        if not samples.size:
            return ""
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(16_000, samples)
            self._recognizer.decode_stream(stream)
            return stream.result.text.strip()


class SenseVoiceASR(_OfflinePcmASR):
    """Decode with the SenseVoice INT8 recognizer."""

    def __init__(self, directory: Path, input_rate: int, threads: int = 2) -> None:
        import sherpa_onnx

        super().__init__(sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=_require_file(directory / "model.int8.onnx"),
            tokens=_require_file(directory / "tokens.txt"),
            sample_rate=16_000, num_threads=threads, provider="cpu", language="auto", use_itn=False,
        ), input_rate)


class Qwen3ASR(_OfflinePcmASR):
    """Local 0.6B CPU recognizer with an optional term list."""

    def __init__(self, directory: Path, input_rate: int, hotwords=(), threads: int = 2, *, fp32=False) -> None:
        import sherpa_onnx

        if not (directory / "tokenizer").is_dir():
            raise FileNotFoundError(directory / "tokenizer")
        factory = getattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", None)
        if factory is None:
            raise RuntimeError("Qwen3-ASR requires sherpa-onnx with Qwen3-ASR support.")
        suffix = "" if fp32 else ".int8"
        if fp32:
            for name in ("encoder.onnx.data", "decoder.onnx.data"):
                _require_file(directory / name)
        super().__init__(factory(
            conv_frontend=_require_file(directory / "conv_frontend.onnx"),
            encoder=_require_file(directory / f"encoder{suffix}.onnx"),
            decoder=_require_file(directory / f"decoder{suffix}.onnx"),
            tokenizer=str(directory / "tokenizer"), sample_rate=16_000, num_threads=threads,
            provider="cpu", max_total_len=512, max_new_tokens=128, hotwords=",".join(hotwords),
        ), input_rate)


from .workbench import chat_usage, event, scope


class ChatCompletions:
    def __init__(self, base_url: str, model: str, api_key: str | None = None) -> None:
        import httpx

        self._url = base_url.rstrip("/")
        if not self._url.endswith("/chat/completions"):
            self._url += "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=5.0), trust_env=False)

    async def __aenter__(self) -> "ChatCompletions":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self._client.aclose()

    @property
    def supports_web_search(self) -> bool:
        return is_deepseek_url(self._url) and bool(self._headers)

    async def choose_tool(self, messages, tools):
        body = {"model": self._model, "messages": [{"role": m.role, "content": m.content} for m in messages],
                "tools": tools, "tool_choice": "auto", "stream": False, "max_tokens": 96}
        if is_deepseek_url(self._url):
            body["thinking"] = {"type": "disabled"}
        usage = None
        try:
            r = await self._client.post(self._url, headers=self._headers, json=body)
            r.raise_for_status()
            data = r.json()
            usage = chat_usage(data.get("usage"))
            calls = data["choices"][0]["message"].get("tool_calls") or []
            if len(calls) != 1 or calls[0].get("type") != "function":
                return None
            function = calls[0]["function"]
            args = json.loads(function["arguments"])
            if isinstance(args, dict):
                return function["name"], args
            return None
        finally:
            event("usage", data=usage)

    async def search_web(self, query):
        if not self.supports_web_search:
            raise RuntimeError("当前端点没有配置联网搜索。")
        r = await self._client.post("https://api.deepseek.com/v1/tools/search", headers=self._headers,
                                    json={"query": query, "count": 4, "need_content": False})
        r.raise_for_status()
        return r.json().get("results", [])

    async def stream(self, messages: Sequence[Message]) -> AsyncGenerator[str, None]:
        body = {
            "model": self._model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "stream": True,
        }
        if is_deepseek_url(self._url):
            # The voice client speaks the answer as soon as content arrives.
            body["thinking"] = {"type": "disabled"}
            if scope.get() is not None:
                body["stream_options"] = {"include_usage": True}
        usage = None
        try:
            async with self._client.stream("POST", self._url, headers=self._headers, json=body) as response:
                response.raise_for_status()
                finished = False
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        return
                    data = json.loads(payload)
                    usage = chat_usage(data.get("usage")) or usage
                    if data.get("error"):
                        raise RuntimeError("The text endpoint returned a streaming error.")
                    for choice in data.get("choices", ()):
                        content = choice.get("delta", {}).get("content")
                        if content:
                            yield content
                        finished |= choice.get("finish_reason") is not None
                if not finished:
                    raise RuntimeError("The text endpoint disconnected before its final event.")
        finally:
            event("usage", data=usage)
