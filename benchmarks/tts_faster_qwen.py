"""Measure CUDA Graph streaming audio delivery and immediate-playback gaps."""

import argparse
import json
import statistics
import wave
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from . import tts_compare as bench
from .asr_compare import ROOT, _elapsed, _p95, _read_jsonl, _write_json
from .tts_light import _revision, _torch_runtime
from .tts_qwen import MODEL, VOICE


CHUNK_SIZE = 12
ENGINE = "faster-qwen"


def load(device):
    torch, memory, config = _torch_runtime(device)
    from faster_qwen3_tts import FasterQwen3TTS

    directory = ROOT / "models" / MODEL
    model = FasterQwen3TTS.from_pretrained(
        str(directory), device="cuda", dtype=torch.bfloat16, backend="torch",
        attn_implementation="sdpa", local_files_only=True,
    )
    config.update(model=MODEL, voice=VOICE, language="Auto", backend="torch",
                  runtime=f"PyTorch {torch.__version__} BF16 SDPA",
                  faster_qwen3_tts=version("faster-qwen3-tts"), qwen_tts_hf=version("qwen-tts-hf"),
                  transformers=version("transformers"), model_revision=_revision(directory),
                  chunk_codec_frames=CHUNK_SIZE, graph_captured=False)

    def generate(text):
        first_run = not config["graph_captured"]
        started = perf_counter_ns()
        for pcm, rate, _ in model.generate_custom_voice_streaming(
            text=text, speaker=VOICE, language="Auto", chunk_size=CHUNK_SIZE,
        ):
            yield pcm.reshape(-1), rate
        if first_run:
            if not all(isinstance(graph.graph, torch.cuda.CUDAGraph)
                       for graph in (model.predictor_graph, model.talker_graph)):
                raise RuntimeError("Expected both predictor and talker CUDA Graphs after warmup.")
            config["graph_captured"] = True
            config["warmup_with_capture_ms"] = _elapsed(started)

    return generate, memory, config


def playback(chunks):
    """Model a PCM queue that starts with the first packet and consumes at sample rate."""
    first = chunks[0]["arrival_ms"]
    deadline = first
    gaps = []
    for chunk in chunks:
        gap = max(0.0, chunk["arrival_ms"] - deadline)
        if gap:
            gaps.append(gap)
        deadline = max(deadline, chunk["arrival_ms"]) + chunk["audio_ms"]
    return {"gap_count": len(gaps), "gap_total_ms": sum(gaps),
            "gap_max_ms": max(gaps, default=0.0), "startup_buffer_extra_ms": sum(gaps)}


def evaluate(run):
    timeline = {sample: [] for sample, _, _ in bench.SAMPLES}

    def observe(sample, arrival_ms, frames, rate):
        chunks = timeline[sample]
        chunks.append({"arrival_ms": arrival_ms, "sample_frames": frames,
                       "audio_ms": 1000 * frames / rate,
                       "interval_ms": arrival_ms - chunks[-1]["arrival_ms"] if chunks else None})

    bench.measure(run, ENGINE, "cuda", False, load=load, on_chunk=observe)
    _write_json(run / "chunk-timeline.json", {
        sample: {"chunks": chunks, "playback": playback(chunks)} for sample, chunks in timeline.items()
    })
    summarize(run)


def summarize(run):
    rows = _read_jsonl(run / f"{ENGINE}.jsonl")
    runtime = json.loads((run / f"{ENGINE}-runtime.json").read_text(encoding="utf-8"))
    timelines = json.loads((run / "chunk-timeline.json").read_text(encoding="utf-8"))
    expected = [(sample, category, text) for sample, category, text in bench.SAMPLES]
    if [(row["id"], row["category"], row["text"]) for row in rows] != expected:
        raise ValueError("The run does not contain all ten fixed benchmark texts.")
    intervals = []
    starts = []
    gaps = []
    first = []
    audio_seconds = 0
    for row in rows:
        trace = timelines[row["id"]]
        chunks = trace["chunks"]
        if (len(chunks) != row["chunks"] or chunks[0]["arrival_ms"] != row["first_chunk_ms"]
                or sum(p["sample_frames"] for p in chunks) != row["sample_frames"]):
            raise ValueError(f"Chunk timeline differs from benchmark row {row['id']}.")
        with wave.open(str(run / row["file"]), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
                1, 2, row["sample_rate"], row["sample_frames"]
            ):
                raise ValueError(f"Unexpected WAV metadata for row {row['id']}.")
        first.append(row["first_chunk_ms"])
        starts.append(chunks[0]["audio_ms"])
        audio_seconds += row["audio_s"]
        intervals.extend(p["interval_ms"] for p in chunks[1:])
        gaps.append(trace["playback"])
    if not runtime["graph_captured"] or not intervals:
        raise ValueError("Expected CUDA Graph capture and multiple yielded audio chunks.")
    rtf = sum(row["total_ms"] for row in rows) / (1000 * audio_seconds)
    gap_rows = sum(bool(p["gap_count"]) for p in gaps)
    lines = [
        "# faster-qwen3-tts 流式对照", "",
        f"{runtime['device']}，{runtime['runtime']}，faster-qwen3-tts {runtime['faster_qwen3_tts']}。"
        f"使用原 Qwen3-TTS 0.6B CustomVoice 权重、Vivian、自动语言和相同十条文本。"
        f"实际捕获了 predictor 和 talker 两个 CUDA Graph，默认块为 {CHUNK_SIZE} 个 codec 帧。", "",
        "| 指标 | 结果 |", "| --- | ---: |",
        f"| 首个非空 PCM 块 p50 / p95 | {statistics.median(first):.0f} / {_p95(first):.0f} ms |",
        f"| 首块音频长度 p50 | {statistics.median(starts):.0f} ms |",
        f"| 块到达间隔 p50 / p95 / 最大 | {statistics.median(intervals):.0f} / {_p95(intervals):.0f} / {max(intervals):.0f} ms |",
        f"| 加权 RTF | {rtf:.3f} |",
        f"| 整卡常驻 / 峰值 | {runtime['card_resident_after_warmup_mib']:.0f} / {runtime['card_peak_mib']:.0f} MiB |",
        f"| PyTorch 保留常驻 / 峰值 | {runtime['torch_after_warmup']['torch_reserved_mib']:.0f} / {runtime['torch_run']['torch_peak_reserved_mib']:.0f} MiB |",
        f"| 首块即播时出现缓冲耗尽的样本 | {gap_rows}/{len(rows)} |",
        f"| 单次最大供给缺口 | {max(p['gap_max_ms'] for p in gaps):.0f} ms |",
        f"| 覆盖本次全部样本所需的额外初始缓冲 | {max(p['startup_buffer_extra_ms'] for p in gaps):.0f} ms |",
        f"| 预热整句，含首次图捕获 | {runtime['warmup_with_capture_ms']:.0f} ms |",
        "", "首包和块间隔在生成器把真实非空 PCM 交到 CPU 时记录。"
        "播放连续性以实际块到达时间和帧数模拟首块即播的队列，未计声卡和操作系统播放链路。"
        "WAV 是原生块拼接，播放间隙另记在时间线上。", "",
        "| 编号 | 首包 | 块数 | 写入音频 | 供给缺口 | 试听 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row, gap in zip(rows, gaps, strict=True):
        lines.append(f"| {row['id']} | {row['first_chunk_ms']:.0f} ms | {row['chunks']} | {row['audio_s']:.2f} s | "
                     f"{gap['gap_count']} 次 / {gap['gap_total_ms']:.0f} ms | [试听]({row['file']}) |")
    lines.extend(("", "[逐块到达时间与队列结果](chunk-timeline.json) · [运行环境](faster-qwen-runtime.json)"))
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run.resolve() / "summary.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.run)
    else:
        evaluate(args.run)


if __name__ == "__main__":
    main()
