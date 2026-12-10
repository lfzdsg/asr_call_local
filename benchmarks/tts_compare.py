"""Compare VITS and Fun-CosyVoice3 on ten fixed spoken replies."""

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import wave
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .asr_compare import MIB, ROOT, Resources, _elapsed, _p95, _read_jsonl, _write_json


COSY_NAME = "Fun-CosyVoice3-0.5B-2512"
COSY_SOURCE = ROOT / ".bench-venvs" / "cosyvoice-src"
COSY_PROMPT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
WARMUP = "你好，这是一条试听测试。"
SAMPLES = (
    ("01", "中文短答", "好，先把重要的文件备份一下。"),
    ("02", "中文连读", "先看看剩余空间。够的话，再把照片复制过去。"),
    ("03", "中英混读", "请用 Python 3.12 打开 backup.py，再检查一下 README。"),
    ("04", "中英混读", "在 Windows 里按 Ctrl 加 S，把文件保存到 C 盘。"),
    ("05", "数字与单位", "这次备份占用三点五个 GB，大约需要 2 分 30 秒。"),
    ("06", "数字与单位", "采样率是 48 千赫兹，音量调到 35%。"),
    ("07", "句中停顿", "等一下……这一步还没完成。别急，先检查进度。"),
    ("08", "疑问", "要保留旧版本吗？你想保留哪一份？"),
    ("09", "轻快", "太好了，备份成功了！我们现在可以继续了。"),
    ("10", "提醒", "先别删除！如果备份打不开，就把原文件留着。"),
)


def _vits_loader():
    from voice_core.local_models import VitsSpeech

    speaker = VitsSpeech(ROOT / "models/vits-icefall-zh-aishell3", output_rate=8000, threads=2, speaker=0)

    def generate(text):
        # Read the native waveform directly, before the application's 48 kHz conversion.
        audio = speaker._tts.generate(text, sid=0, speed=1.0)
        yield np.asarray(audio.samples, dtype="float32"), audio.sample_rate

    return generate, lambda: {}, {"device": "CPU", "model": "VITS AISHELL3", "speaker": 0,
                                   "sherpa_onnx": version("sherpa-onnx")}


def _cosy_loader(device: str, fp32: bool):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(COSY_SOURCE))
    sys.path.insert(0, str(COSY_SOURCE / "third_party" / "Matcha-TTS"))
    import torch
    from cosyvoice.cli.cosyvoice import AutoModel

    torch.set_num_threads(4)
    torch.manual_seed(421)
    use_gpu = device == "cuda"
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("RTX 4060 CUDA is unavailable in this benchmark environment.")
    if use_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    model_dir = ROOT / "models" / COSY_NAME
    prompt = COSY_SOURCE / "asset" / "zero_shot_prompt.wav"
    use_fp16 = use_gpu and not fp32
    engine = AutoModel(model_dir=str(model_dir), fp16=use_fp16, load_trt=False, load_vllm=False)
    if use_gpu and engine.model.device.type != "cuda":
        raise RuntimeError("CosyVoice did not load its synthesis model on CUDA.")
    if not engine.frontend.text_frontend:
        raise RuntimeError("CosyVoice text normalization did not load. Check the benchmark's WeText installation.")
    engine.add_zero_shot_spk(COSY_PROMPT, str(prompt), "benchmark")
    initial_hop = engine.model.token_hop_len
    if use_gpu:
        torch.cuda.synchronize()

    def generate(text):
        # The upstream generator increases the hop in place. Start each test from the same hop.
        engine.model.token_hop_len = initial_hop
        for pack in engine.inference_zero_shot(text, "", "", zero_shot_spk_id="benchmark", stream=True):
            samples = pack["tts_speech"].detach().cpu().float().numpy().reshape(-1)
            yield samples, engine.sample_rate

    def memory():
        if not use_gpu:
            return {}
        return {"torch_allocated_mib": torch.cuda.memory_allocated() / MIB,
                "torch_reserved_mib": torch.cuda.memory_reserved() / MIB,
                "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB}

    revision = model_dir / "benchmark-revision.txt"
    return generate, memory, {"device": torch.cuda.get_device_name() if use_gpu else "CPU", "model": COSY_NAME,
                              "runtime": f"PyTorch {torch.__version__} {'FP16 autocast' if use_fp16 else 'FP32'}",
                              "frontend": engine.frontend.text_frontend, "stream": True,
                              "wetext_version": version("wetext"),
                              "initial_token_hop_per_utterance": initial_hop,
                              "model_revision": revision.read_text(encoding="utf-8-sig").strip() if revision.exists() else None,
                              "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest()}


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError(f"Invalid or silent audio: {path}")
    pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())


def measure(run: Path, engine: str, device: str, fp32: bool, *, load=None, on_chunk=None) -> None:
    run.mkdir(parents=True, exist_ok=True)
    samples = [{"id": sample, "category": category, "text": text} for sample, category, text in SAMPLES]
    manifest = run / "texts.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != samples:
        raise ValueError("The fixed TTS text set changed. Use a new run directory.")
    _write_json(manifest, samples)
    target = run / engine
    target.mkdir(exist_ok=True)
    random.seed(421)
    np.random.seed(421)
    with Resources() as resources, (run / f"{engine}.jsonl").open("w", encoding="utf-8") as file:
        print(f"Loading {engine}...", flush=True)
        load_start = perf_counter_ns()
        if load is None:
            generate, gpu_metrics, config = _vits_loader() if engine == "vits" else _cosy_loader(device, fp32)
        else:
            generate, gpu_metrics, config = load(device)
        load_ms = _elapsed(load_start)
        card_after_load = resources._vram()
        print(f"Warming up {engine} on {config['device']}...", flush=True)
        for _ in generate(WARMUP):
            pass
        card_resident = resources._vram()
        torch_resident = gpu_metrics()
        for row in samples:
            started = perf_counter_ns()
            chunks = []
            first_ms = None
            rate = 0
            for chunk, sample_rate in generate(row["text"]):
                if not chunk.size:
                    continue
                if rate and sample_rate != rate:
                    raise ValueError(f"Sample rate changed during utterance {row['id']}.")
                rate = sample_rate
                arrival_ms = _elapsed(started) if first_ms is None or on_chunk is not None else None
                if first_ms is None:
                    first_ms = arrival_ms
                if on_chunk is not None:
                    on_chunk(row["id"], arrival_ms, chunk.size, rate)
                chunks.append(chunk.copy())
            total_ms = _elapsed(started)
            if not chunks or not rate:
                raise ValueError(f"No audio generated for utterance {row['id']}.")
            native = np.concatenate(chunks)
            duration = native.size / rate
            path = target / f"{row['id']}.wav"
            _write_wav(path, native, rate)
            out = {**row, "file": path.relative_to(run).as_posix(), "sample_rate": rate,
                   "sample_frames": int(native.size), "audio_s": duration, "chunks": len(chunks),
                   "first_chunk_ms": first_ms, "total_ms": total_ms, "rtf": total_ms / (1000 * duration),
                   "peak": float(np.abs(native).max()), "clipped_samples": int(np.count_nonzero(np.abs(native) >= 1))}
            file.write(json.dumps(out, ensure_ascii=False) + "\n")
            file.flush()
            print(f"{engine} {row['id']}: {duration:.2f}s, 首段 {first_ms:.0f}ms, RTF {out['rtf']:.3f}", flush=True)
        torch_peak = gpu_metrics()

    _write_json(run / f"{engine}-runtime.json", {**config, "load_ms": load_ms,
                "card_before_mib": resources.baseline_vram, "card_after_load_mib": card_after_load,
                "card_resident_after_warmup_mib": card_resident, "card_peak_mib": resources.vram_peak,
                "rss_peak_mib": resources.ram_peak, "torch_after_warmup": torch_resident, "torch_run": torch_peak})


def summarize(run: Path) -> None:
    lines = ["# 第三阶段 TTS 试听对比", "", "两个模型收到完全相同的 10 条文本。WAV 保留各自原生采样率与音量。",
             "首段延迟含文本前端，预热后计时。VITS 整段返回，CosyVoice 使用流式输出。", "",
             "| 模型 | 设备 | 首段 p50 / p95 | 加权 RTF | GPU 常驻 / 峰值 | 原生采样率 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    all_rows = []
    for engine in ("vits", "cosyvoice"):
        rows = _read_jsonl(run / f"{engine}.jsonl")
        if [row["id"] for row in rows] != [row[0] for row in SAMPLES]:
            raise ValueError(f"{engine} requires ten complete voiced rows in manifest order.")
        runtime = json.loads((run / f"{engine}-runtime.json").read_text(encoding="utf-8"))
        all_rows.append(rows)
        first = [row["first_chunk_ms"] for row in rows]
        rtf = sum(row["total_ms"] for row in rows) / (1000 * sum(row["audio_s"] for row in rows))
        if peak := runtime["torch_run"]:
            gpu = f"{runtime['torch_after_warmup']['torch_reserved_mib']:.0f} / {peak['torch_peak_reserved_mib']:.0f} MiB（Torch 保留）"
        else:
            gpu = "CPU"
        lines.append(f"| {runtime['model']} | {runtime['device']} | {statistics.median(first):.0f} / {_p95(first):.0f} ms | "
                     f"{rtf:.3f} | {gpu} | {rows[0]['sample_rate']} Hz |")
        if engine == "cosyvoice":
            baseline = runtime["card_before_mib"]
            resident = runtime["card_resident_after_warmup_mib"]
            card_peak = runtime["card_peak_mib"]
            if all(value is not None for value in (baseline, resident, card_peak)):
                lines.extend(("", f"NVML 整卡显存含桌面占用。运行前 {baseline:.0f} MiB，"
                                  f"预热后 {resident:.0f} MiB，采样峰值 {card_peak:.0f} MiB。"))
    lines.extend(("", "## 试听", "", "| 编号 | 对比点 | 文本 | VITS | CosyVoice3 |",
                  "| --- | --- | --- | --- | --- |"))
    for vits, cosy in zip(*all_rows, strict=True):
        if vits["text"] != cosy["text"]:
            raise ValueError("The engines were not fed identical text.")
        lines.append(f"| {vits['id']} | {vits['category']} | {vits['text']} | [试听]({vits['file']}) | [试听]({cosy['file']}) |")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run.resolve() / "summary.md", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=("vits", "cosyvoice"))
    action.add_argument("--summary", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.run)
    else:
        measure(args.run, args.model, args.device, args.fp32)


if __name__ == "__main__":
    main()
