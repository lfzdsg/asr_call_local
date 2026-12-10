"""Compare three ASR runtimes with the same local, complete recordings."""

import argparse
import hashlib
import json
import re
import shutil
import statistics
import threading
import unicodedata
import wave
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil
import soxr


ROOT = Path(__file__).resolve().parent.parent
RATE = 16_000
MIB = 1024 ** 2
OLD = {"backup", "contrast", "quiet", "pause", "ending"}
NEW = {f"asr-{index:02}" for index in range(1, 16)}
MODELS = {
    "zipformer": ("sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16", "CPU / 混合 INT8"),
    "sensevoice": ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09", "CPU / INT8 ONNX"),
    "qwen": ("Qwen3-ASR-0.6B", "CUDA / BF16 Transformers"),
    "qwen-onnx": ("sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25", "CPU / INT8 ONNX"),
}
TERMS = re.compile(r"备份|备注|移动硬盘|麦克风|第一步|四万八千赫兹|python|3\.12|c\s*盘|gb", re.I)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)


def prepare(run: Path, first: Path) -> None:
    earlier = [row for row in _read_jsonl(first / "recordings.jsonl") if row["id"] in OLD]
    new = _read_jsonl(run / "recordings.jsonl")
    if len(earlier) != 5 or {row["id"] for row in earlier} != OLD:
        raise ValueError("Five complete phase-one samples are required.")
    if len(new) != 15 or {row["id"] for row in new} != NEW:
        missing = NEW - {row["id"] for row in new}
        raise ValueError(f"Expected exactly 15 new recordings. Missing: {', '.join(sorted(missing))}")

    copied = run / "original" / "phase1"
    copied.mkdir(parents=True, exist_ok=True)
    canonical = run / "input16"
    canonical.mkdir(exist_ok=True)
    dataset = []
    for recordings, source in ((earlier, first), (new, run)):
        for row in recordings:
            sample = row["id"]
            original = source / row["file"]
            if source == first:
                original = Path(shutil.copyfile(original, copied / original.name))
            with wave.open(str(original), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1, 2, 48000, row["frames"]):
                    raise ValueError(f"Unexpected PCM format or length: {original}")
                pcm = wav.readframes(wav.getnframes())
            if len(pcm) != row["frames"] * 2:
                raise ValueError(f"Truncated WAV data: {original}")
            signal = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
            samples = soxr.resample(signal, 48000, RATE, quality="HQ")
            if len(samples) != round(len(signal) / 3):
                raise ValueError(f"Unexpected resampling length: {sample}")
            target = canonical / f"{sample}.wav"
            _write_wav(target, np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes())
            peak = float(np.abs(signal).max())
            tail = signal[-4800:]
            duration = len(samples) / RATE
            dataset.append({"id": sample, "reference": row["reference"], "source": source.name,
                            "original": original.relative_to(run).as_posix(), "input": target.relative_to(run).as_posix(),
                            "duration_s": duration, "input_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                            "peak_dbfs": round(20 * np.log10(max(1e-8, peak)), 1),
                            "last_100ms_dbfs": round(10 * np.log10(max(1e-16, float(np.mean(tail ** 2)))), 1)})
    _write_json(run / "dataset.json", dataset)
    print(f"已生成 {len(dataset)} 条相同的 16 kHz PCM16 模型输入。", flush=True)


class Resources:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.baseline_ram = self.ram_peak = self._ram()
        self.gpu = self.baseline_vram = self.vram_peak = None
        self.stopped = threading.Event()
        self.sampler = threading.Thread(target=self._poll, daemon=True)
        import pynvml

        self.nvml = pynvml
        try:
            self.nvml.nvmlInit()
            self.gpu = self.nvml.nvmlDeviceGetHandleByIndex(0)
            self.baseline_vram = self.vram_peak = self._vram()
        except pynvml.NVMLError:
            self.gpu = None

    def _ram(self) -> float:
        return self.process.memory_info().rss / MIB

    def _vram(self) -> float | None:
        if self.gpu is None:
            return None
        try:
            return self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).used / MIB
        except self.nvml.NVMLError:
            return None

    def sample(self) -> None:
        self.ram_peak = max(self.ram_peak, self._ram())
        gpu_used = self._vram()
        if gpu_used is not None:
            self.vram_peak = max(self.vram_peak or 0, gpu_used)

    def _poll(self) -> None:
        while not self.stopped.wait(0.05):
            self.sample()

    def __enter__(self) -> "Resources":
        self.sampler.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.stopped.set()
        self.sampler.join()
        self.sample()
        if self.gpu is not None:
            self.nvml.nvmlShutdown()


def _read_input(run: Path, item: dict) -> bytes:
    path = run / item["input"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["input_sha256"]:
        raise ValueError(f"Input changed after preparation: {path}")
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes())


def _elapsed(start_ns: int) -> float:
    return (perf_counter_ns() - start_ns) / 1e6


def _load_engine(engine: str, directory: Path):
    if engine == "zipformer":
        from voice_core.local_models import ZipformerASR

        recognizer = ZipformerASR(directory, RATE, threads=2)

        def decode(pcm: bytes, start_ns: int):
            recognizer.start()
            first = input_ms = None
            for offset in range(0, len(pcm), 640):
                block = pcm[offset:offset + 640]
                if recognizer.accept(block) and first is None:
                    first = _elapsed(start_ns)
                    input_ms = (offset + len(block)) / (RATE * 2) * 1000
            return recognizer.finish(), first, input_ms

        return decode, lambda: {}, {"sherpa-onnx": version("sherpa-onnx")}

    if engine in ("sensevoice", "qwen-onnx"):
        import sherpa_onnx

        if engine == "sensevoice":
            recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(directory / "model.int8.onnx"), tokens=str(directory / "tokens.txt"),
                sample_rate=RATE, num_threads=2, provider="cpu", language="auto", use_itn=False,
            )
        else:
            recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(directory / "conv_frontend.onnx"), encoder=str(directory / "encoder.int8.onnx"),
                decoder=str(directory / "decoder.int8.onnx"), tokenizer=str(directory / "tokenizer"),
                sample_rate=RATE, num_threads=2, provider="cpu", max_total_len=512, max_new_tokens=128,
            )

        def decode(pcm: bytes, start_ns: int):
            stream = recognizer.create_stream()
            stream.accept_waveform(RATE, np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768)
            recognizer.decode_stream(stream)
            raw = stream.result.text
            return re.sub(r"<\|[^|]+\|>", "", raw).strip(), None, None

        return decode, lambda: {}, {"sherpa-onnx": version("sherpa-onnx")}

    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen ASR requires the CUDA benchmark environment.")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    model = Qwen3ASRModel.from_pretrained(
        str(directory), dtype=torch.bfloat16, device_map="cuda:0", max_inference_batch_size=1, max_new_tokens=128,
    )
    torch.cuda.synchronize()

    def decode(pcm: bytes, start_ns: int):
        signal = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        result = model.transcribe(audio=(signal, RATE), language=None)[0]
        torch.cuda.synchronize()
        return result.text.strip(), None, None

    def gpu_metrics():
        return {"torch_allocated_peak_mib": torch.cuda.max_memory_allocated() / MIB,
                "torch_reserved_peak_mib": torch.cuda.max_memory_reserved() / MIB}

    return decode, gpu_metrics, {"torch": version("torch"), "qwen-asr": version("qwen-asr"),
                                  "transformers": version("transformers")}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


def _edits(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        row = [index]
        for column, actual in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (expected != actual)))
        previous = row
    return previous[-1]


def _check_terms(reference: str, hypothesis: str) -> dict:
    expected = [_normalize(match.group()) for match in TERMS.finditer(reference)]
    offset = 0
    missing = []
    for term in expected:
        match = hypothesis.find(term, offset)
        if match == -1:
            missing.append(term)
        else:
            offset = match + len(term)
    return {"expected_terms": expected, "missing_terms": missing}


def measure(run: Path, engine: str) -> None:
    dataset = json.loads((run / "dataset.json").read_text(encoding="utf-8"))
    if len(dataset) != 20:
        raise ValueError("The phase-two data set must have exactly 20 recordings.")
    # Load and verify inputs before timing any model work.
    inputs = [_read_input(run, sample) for sample in dataset]
    model_name, settings = MODELS[engine]
    directory = ROOT / "models" / model_name
    with Resources() as resources, (run / f"{engine}.jsonl").open("w", encoding="utf-8") as file:
        load_started = perf_counter_ns()
        decode, metrics, environment = _load_engine(engine, directory)
        load_ms = _elapsed(load_started)
        decode(inputs[0], perf_counter_ns())
        print(f"{engine}: 已预热，开始测 20 条。", flush=True)
        for sample, pcm in zip(dataset, inputs, strict=True):
            start_ns = perf_counter_ns()
            hypothesis, partial, partial_input_ms = decode(pcm, start_ns)
            ms = _elapsed(start_ns)
            ref, hyp = map(_normalize, (sample["reference"], hypothesis))
            result = {"id": sample["id"], "reference": sample["reference"], "hypothesis": hypothesis,
                      "reference_chars": len(ref), "edits": _edits(ref, hyp), "duration_s": sample["duration_s"],
                      "final_ms": ms, "first_partial_compute_ms": partial, "audio_consumed_at_first_partial_ms": partial_input_ms,
                      "rtf": ms / (sample["duration_s"] * 1e3), **_check_terms(sample["reference"], hyp)}
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{engine} {sample['id']}: {hypothesis} ({ms:.0f} ms)", flush=True)
        model_memory = metrics()
    revision = directory / "benchmark-revision.txt"
    _write_json(run / f"{engine}-runtime.json", {"model": model_name, "settings": settings, "packages": environment,
                "revision": revision.read_text(encoding="utf-8-sig").strip() if revision.exists() else None,
                "load_ms": load_ms, "rss_before_mib": resources.baseline_ram, "rss_peak_mib": resources.ram_peak,
                "card_before_mib": resources.baseline_vram, "card_peak_mib": resources.vram_peak, **model_memory})


def _p95(values: list[float]) -> float:
    return float(np.percentile(values, 95))


def summarize(run: Path, qwen_engine: str) -> None:
    lines = ["# 第二阶段本机 ASR 对比", "", "20 条真人录音，统一 16 kHz PCM16，绕过应用 VAD。",
             "文字参考来自屏幕上的朗读提示，未做逐字复听校对。CER 只做 Unicode、大小写、标点和空格归一，数字读法差异可能计错。", "",
             "| 模型 | CER | 关键字命中 | 最终文本 p50 / p95 | 平均 RTF | 峰值 RAM | 显存 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows_by_engine = {}
    for engine in ("zipformer", "sensevoice", qwen_engine):
        _, settings = MODELS[engine]
        rows = _read_jsonl(run / f"{engine}.jsonl")
        runtime = json.loads((run / f"{engine}-runtime.json").read_text(encoding="utf-8"))
        if len(rows) != 20:
            raise ValueError(f"{engine} does not have 20 results.")
        rows_by_engine[engine] = rows
        edits = sum(row["edits"] for row in rows)
        chars = sum(row["reference_chars"] for row in rows)
        terms = sum(len(row["expected_terms"]) for row in rows)
        missing = sum(len(row["missing_terms"]) for row in rows)
        latencies = [row["final_ms"] for row in rows]
        rtf = sum(latencies) / (1000 * sum(row["duration_s"] for row in rows))
        gpu = "CPU" if engine != "qwen" else f"{runtime['torch_reserved_peak_mib']:.0f} MiB（Torch 保留峰值）"
        lines.append(f"| {engine}（{settings}） | {edits / chars:.1%} ({edits}/{chars}) | {terms - missing}/{terms} | "
                     f"{statistics.median(latencies):.0f} / {_p95(latencies):.0f} ms | {rtf:.3f} | {runtime['rss_peak_mib']:.0f} MiB | {gpu} |")

    partials = [row["audio_consumed_at_first_partial_ms"] for row in rows_by_engine["zipformer"]
                if row["audio_consumed_at_first_partial_ms"] is not None]
    lines.extend(("", f"Zipformer 首次部分文本前消耗的输入音频中位数为 {statistics.median(partials):.0f} ms。"
                  if partials else "Zipformer 在结束请求前未产生部分文本。",
                  "本次 SenseVoice 与 Qwen 为离线整段模式，只有最终文本时间。上述时间从预热后提交输入算起。",
                  "", "| 样本 | 参考提示 | Zipformer | SenseVoiceSmall | Qwen3-ASR |",
                  "| --- | --- | --- | --- | --- |"))
    for zip_row, sense_row, qwen_row in zip(*rows_by_engine.values(), strict=True):
        if len({row["id"] for row in (zip_row, sense_row, qwen_row)}) != 1:
            raise ValueError("Result sample order differs between engines.")
        cells = [zip_row["id"], zip_row["reference"], zip_row["hypothesis"], sense_row["hypothesis"], qwen_row["hypothesis"]]
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") or "（空）" for cell in cells) + " |")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run.resolve() / "summary.md", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-from", type=Path)
    action.add_argument("--model", choices=MODELS)
    action.add_argument("--config", type=Path, help="Run the ASR backend selected by this standalone config.")
    action.add_argument("--summary", action="store_true")
    parser.add_argument("--qwen-engine", choices=("qwen", "qwen-onnx"), default="qwen",
                        help="Select the Qwen runtime included in the three-model summary.")
    args = parser.parse_args()
    if args.prepare_from:
        prepare(args.run, args.prepare_from)
    elif args.summary:
        summarize(args.run, args.qwen_engine)
    elif args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        backend = config["backends"].get(config["default"])
        if backend not in MODELS:
            parser.error("The ASR config must select a supported backend.")
        measure(args.run, backend)
    else:
        measure(args.run, args.model)


if __name__ == "__main__":
    main()
