"""Collect a diagnostic timeline while running the unchanged CosyVoice TTS benchmark."""

import argparse
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from threading import Event, Thread, get_ident
from time import perf_counter_ns
from unittest.mock import patch

from . import tts_compare as tts
from .asr_compare import _write_json


class TimedTokens(list):
    def __init__(self, arrivals, stamp):
        super().__init__()
        self.arrivals = arrivals
        self.stamp = stamp

    def append(self, token):
        super().append(token)
        self.arrivals.append(self.stamp())


class Profile:
    def __init__(self, torch, nvml, stack):
        self.torch = torch
        self.nvml = nvml
        self.stack = stack
        self.main_thread = get_ident()
        self.llm_thread = None
        self.origin = perf_counter_ns()
        self.active = None
        self.engine = None
        self.samples = {}
        self.reference = []
        self.utilization = []
        self.gpu_events = []
        self.sample_ids = iter(["warmup", *(sample[0] for sample in tts.SAMPLES)])

    def stamp(self):
        return (perf_counter_ns() - self.origin) / 1e6

    def install(self, obj, name, wrapper):
        self.stack.enter_context(patch.object(obj, name, wrapper(getattr(obj, name))))

    def timing(self, name, group=None, use_cuda_events=False):
        def wrap(original):
            @wraps(original)
            def invoke(*args, **kwargs):
                row = self.active
                target = row.get(group) if row is not None and group else row
                if target is None:
                    return original(*args, **kwargs)
                if use_cuda_events:
                    start = self.torch.cuda.Event(enable_timing=True)
                    end = self.torch.cuda.Event(enable_timing=True)
                    start.record()
                before = self.stamp()
                result = original(*args, **kwargs)
                interval = [before, self.stamp()]
                target.setdefault(name, []).append(interval)
                if use_cuda_events:
                    end.record()
                    self.gpu_events.append((target, name, start, end))
                return result
            return invoke
        return wrap

    def attach(self, engine):
        self.engine = engine
        model, frontend = engine.model, engine.frontend
        for name, label in (
            ("text_normalize", "text_normalize"),
            ("_extract_text_token", "text_tokenize"),
            ("_extract_speech_feat", "reference_mel"),
            ("_extract_speech_token", "reference_tokenizer"),
            ("_extract_spk_embedding", "reference_speaker"),
            ("add_zero_shot_spk", "register_reference"),
        ):
            self.install(engine if name == "add_zero_shot_spk" else frontend, name, self.timing(label))
        self.install(model.llm.llm, "forward_one_step", self.timing("llm_forward_host"))
        self.install(model.llm, "sampling_ids", self.timing("llm_sampling_host"))
        self.install(model.flow, "inference", self.timing("flow", "current_chunk", use_cuda_events=True))
        self.install(model.hift, "inference", self.timing("vocoder", "current_chunk", use_cuda_events=True))
        self.install(self.torch.cuda, "empty_cache", self.timing("cuda_empty_cache"))
        self.install(self.torch.cuda.Stream, "synchronize", self.timing("cuda_stream_synchronize"))

        def wrap_llm(original):
            @wraps(original)
            def invoke(text, prompt_text, tokens, embedding, uuid):
                row = self.active
                self.llm_thread = get_ident()
                model.tts_speech_token_dict[uuid] = TimedTokens(row["token_arrivals_ms"], self.stamp)
                row["llm_start_ms"] = self.stamp()
                try:
                    return original(text, prompt_text, tokens, embedding, uuid)
                finally:
                    row["llm_done_ms"] = self.stamp()
                    self.llm_thread = None
            return invoke

        def wrap_chunk(original):
            @wraps(original)
            def invoke(token, prompt_token, prompt_feat, embedding, token_offset, uuid,
                       stream=False, finalize=False, speed=1.0):
                row = self.active
                chunk = {"start_ms": self.stamp(), "speech_tokens": token.shape[1],
                         "reference_tokens": prompt_token.shape[1], "token_offset": token_offset,
                         "available_tokens": len(model.tts_speech_token_dict[uuid]),
                         "finalize": finalize}
                row["chunks"].append(chunk)
                row["current_chunk"] = chunk
                output = original(token, prompt_token, prompt_feat, embedding, token_offset, uuid,
                                  stream=stream, finalize=finalize, speed=speed)
                chunk["wave_enqueued_ms"] = self.stamp()
                return output
            return invoke

        def wrap_scalar(name):
            def wrap(original):
                @wraps(original)
                def invoke(tensor):
                    row = self.active
                    if row is None or not tensor.is_cuda or get_ident() != self.llm_thread:
                        return original(tensor)
                    start = self.stamp()
                    value = original(tensor)
                    row.setdefault(name, []).append([start, self.stamp()])
                    return value
                return invoke
            return wrap

        def wrap_cpu(original):
            @wraps(original)
            def invoke(tensor, *args, **kwargs):
                row = self.active
                chunk = row.get("current_chunk") if row is not None else None
                if chunk is None or not tensor.is_cuda or get_ident() != self.main_thread:
                    return original(tensor, *args, **kwargs)
                start = self.stamp()
                value = original(tensor, *args, **kwargs)
                chunk.setdefault("cuda_to_cpu", []).append([start, self.stamp(), tensor.numel() * tensor.element_size()])
                return value
            return invoke

        def wrap_to(original):
            @wraps(original)
            def invoke(tensor, *args, **kwargs):
                row = self.active
                if row is None or tensor.device.type != "cpu":
                    return original(tensor, *args, **kwargs)
                start = self.stamp()
                value = original(tensor, *args, **kwargs)
                if value.is_cuda:
                    group = "llm_host_to_cuda" if get_ident() == self.llm_thread else "main_host_to_cuda"
                    row.setdefault(group, []).append([start, self.stamp(), value.numel() * value.element_size()])
                return value
            return invoke

        self.install(model, "llm_job", wrap_llm)
        self.install(model, "token2wav", wrap_chunk)
        self.install(self.torch.Tensor, "item", wrap_scalar("llm_cuda_item"))
        self.install(self.torch.Tensor, "__bool__", wrap_scalar("llm_cuda_bool"))
        self.install(self.torch.Tensor, "cpu", wrap_cpu)
        self.install(self.torch.Tensor, "to", wrap_to)

    def wrap_loader(self, original):
        @wraps(original)
        def load(*args, **kwargs):
            self.active = {"id": "initial_registration"}
            try:
                generate, memory, config = original(*args, **kwargs)
                self.reference.append(self.active)
            finally:
                self.active = None

            def generate_profiled(text):
                sample_id = next(self.sample_ids)
                row = {"start_ms": self.stamp(), "chunks": [], "token_arrivals_ms": []}
                self.active = self.samples[sample_id] = row
                try:
                    for pcm, rate in generate(text):
                        chunk = row["chunks"][-1]
                        chunk["yield_ms"] = self.stamp()
                        chunk["audio_ms"] = pcm.size * 1000 / rate
                        yield pcm, rate
                finally:
                    row["end_ms"] = self.stamp()
                    row.pop("current_chunk", None)
                    self.active = None
            return generate_profiled, memory, config
        return load

    def sample_gpu(self, stop, gpu):
        while not stop.is_set():
            util = self.nvml.nvmlDeviceGetUtilizationRates(gpu)
            self.utilization.append([self.stamp(), util.gpu, util.memory])
            stop.wait(0.1)

    def finish(self, run):
        # Read CUDA timestamps after the WAV transfers and the stock stream synchronization.
        for chunk, name, start, end in self.gpu_events:
            chunk[name + "_cuda_ms"] = start.elapsed_time(end)
        model, frontend = self.engine.model, self.engine.frontend
        prompt_path = str(tts.COSY_SOURCE / "asset" / "zero_shot_prompt.wav")
        speaker = frontend.spk2info["benchmark"]
        for index in range(3):
            self.active = {"id": f"registration_probe_{index + 1}"}
            self.engine.add_zero_shot_spk(tts.COSY_PROMPT, prompt_path, "profile_probe")
            self.reference.append(self.active)
            self.active = None
        _write_json(run / "timeline.json", {
            "units": "milliseconds from profiler start; transfers also contain bytes",
            "sample_rate": self.engine.sample_rate,
            "reference_tokens": int(speaker["flow_prompt_speech_token"].shape[1]),
            "reference_mel_frames": int(speaker["prompt_speech_feat"].shape[1]),
            "lookahead_tokens": model.flow.pre_lookahead_len,
            "initial_hop": model.token_max_hop_len // 4,
            "hop_growth": model.stream_scale_factor,
            "max_hop": model.token_max_hop_len,
            "onnx_providers": {"speaker_embedding": frontend.campplus_session.get_providers(),
                               "reference_tokenizer": frontend.speech_tokenizer_session.get_providers()},
            "nvml_samples": self.utilization,
            "reference_encoding": self.reference,
            "utterances": self.samples,
        })


def run_profile(run):
    sys.path.insert(0, str(tts.COSY_SOURCE))
    sys.path.insert(0, str(tts.COSY_SOURCE / "third_party" / "Matcha-TTS"))
    import pynvml
    import torch
    from cosyvoice.cli import cosyvoice

    with ExitStack() as stack:
        profile = Profile(torch, pynvml, stack)
        original_auto_model = cosyvoice.AutoModel

        def load(*args, **kwargs):
            engine = original_auto_model(*args, **kwargs)
            profile.attach(engine)
            return engine

        stack.enter_context(patch.object(cosyvoice, "AutoModel", load))
        profile.install(tts, "_cosy_loader", profile.wrap_loader)
        pynvml.nvmlInit()
        stack.callback(pynvml.nvmlShutdown)
        stop = Event()
        sampler = Thread(target=profile.sample_gpu, args=(stop, pynvml.nvmlDeviceGetHandleByIndex(0)))
        sampler.start()
        try:
            tts.measure(run, "cosyvoice", "cuda", False)
        finally:
            stop.set()
            sampler.join()
        profile.finish(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run_profile(parser.parse_args().run)


if __name__ == "__main__":
    main()
