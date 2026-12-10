"""Local CUDA Graph speech output for the cascade."""

import os
from collections.abc import Generator
from contextlib import closing
from pathlib import Path


class FasterQwenSpeech:
    def __init__(self, directory: Path, output_rate: int, speaker: str = "Vivian") -> None:
        self._directory = directory
        self._output_rate = output_rate
        self._speaker = speaker
        self._model = None

    def warmup(self) -> None:
        if self._model is not None:
            return
        if not (self._directory / "model.safetensors").is_file():
            raise FileNotFoundError(f"Qwen3-TTS weights are missing: {self._directory}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from faster_qwen3_tts import FasterQwen3TTS

        if not torch.cuda.is_available():
            raise RuntimeError("faster-qwen3-tts requires a CUDA GPU and a CUDA build of PyTorch.")
        self._model = FasterQwen3TTS.from_pretrained(
            str(self._directory), device="cuda", dtype=torch.bfloat16,
            backend="torch", attn_implementation="sdpa", local_files_only=True,
        )
        for _ in self.stream_pcm("你好，语音已就绪。"):
            pass
        if not all(isinstance(graph.graph, torch.cuda.CUDAGraph)
                   for graph in (self._model.predictor_graph, self._model.talker_graph)):
            raise RuntimeError("faster-qwen3-tts did not capture both CUDA Graphs.")

    def stream_pcm(self, text: str) -> Generator[bytes, None, None]:
        import numpy as np
        import soxr

        if self._model is None:
            raise RuntimeError("Warm up faster-qwen3-tts before synthesizing speech.")
        rate = None
        resampler = None

        def pcm16(samples):
            return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()

        with closing(self._model.generate_custom_voice_streaming(
            text=text, speaker=self._speaker, language="Auto", chunk_size=12,
        )) as pieces:
            for audio, input_rate, _ in pieces:
                if rate is None:
                    rate = input_rate
                    if rate != self._output_rate:
                        resampler = soxr.ResampleStream(rate, self._output_rate, 1, dtype="float32", quality="HQ")
                elif rate != input_rate:
                    raise RuntimeError("TTS changed sample rate within an utterance.")
                samples = np.asarray(audio, dtype=np.float32).reshape(-1)
                if samples.size:
                    if resampler is not None:
                        samples = resampler.resample_chunk(samples)
                    if samples.size:
                        yield pcm16(samples)
            if resampler is not None:
                tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
                if tail.size:
                    yield pcm16(tail)
