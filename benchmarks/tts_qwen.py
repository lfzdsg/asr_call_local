"""Run Qwen3-TTS CustomVoice on the same fixed texts as the local TTS comparison."""

import argparse
import json
import os
import statistics
from importlib.metadata import version
from pathlib import Path

from . import tts_compare as bench
from .asr_compare import ROOT, _p95, _read_jsonl
from .tts_light import _revision, _torch_runtime


MODEL = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
VOICE = "Vivian"


def load(device):
    torch, memory, config = _torch_runtime(device)
    from qwen_tts import Qwen3TTSModel

    directory = ROOT / "models" / MODEL
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        str(directory), device_map={"": device}, dtype=dtype,
        attn_implementation="sdpa", local_files_only=True,
    )
    if model.device.type != device:
        raise RuntimeError(f"Qwen3-TTS loaded on {model.device} instead of {device}.")

    def generate(text):
        audio, rate = model.generate_custom_voice(text=text, language="Auto", speaker=VOICE)
        yield audio[0].reshape(-1), rate

    precision = "BF16" if device == "cuda" else "FP32"
    return generate, memory, {
        **config, "model": MODEL, "voice": VOICE, "language": "Auto",
        "source": f"Qwen/{MODEL}", "model_revision": _revision(directory),
        "runtime": f"PyTorch {torch.__version__} {precision} SDPA",
        "qwen_tts_version": version("qwen-tts"), "transformers": version("transformers"),
        "output_mode": "整条返回",
    }


def summarize(run):
    baselines = ROOT / "benchmarks/results/tts-light-20261209"
    expected = [dict(zip(("id", "category", "text"), row)) for row in bench.SAMPLES]
    lines = ["# Qwen3-TTS 本地试听对照", "",
             "沿用原有 10 条文本、预热和计时方法。Qwen3-TTS 使用 Vivian、自动语言识别，官方接口整条返回。"
             "Kokoro 和 MeloTTS 来自先前同机基准。", "",
             "| 模型 | 首段 p50 / p95 | 加权 RTF | 整卡常驻 / 峰值 | PyTorch 保留常驻 / 峰值 | 原生 WAV |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, folder in (("qwen", run), ("kokoro", baselines), ("melo", baselines)):
        rows = _read_jsonl(folder / f"{key}.jsonl")
        if [{k: r[k] for k in ("id", "category", "text")} for r in rows] != expected:
            raise ValueError(f"{key} does not contain the ten fixed benchmark texts.")
        runtime = json.loads((folder / f"{key}-runtime.json").read_text(encoding="utf-8"))
        if key == "qwen":
            qwen_rows = rows
        first = [r["first_chunk_ms"] for r in rows]
        rtf = sum(r["total_ms"] for r in rows) / (1000 * sum(r["audio_s"] for r in rows))
        card = "—"
        tensor = "—"
        if runtime["torch_run"]:
            resident = runtime["card_resident_after_warmup_mib"]
            peak = runtime["card_peak_mib"]
            if resident is not None and peak is not None:
                card = f"{resident:.0f} / {peak:.0f} MiB"
            tensor = (f"{runtime['torch_after_warmup']['torch_reserved_mib']:.0f} / "
                      f"{runtime['torch_run']['torch_peak_reserved_mib']:.0f} MiB")
        lines.append(f"| {runtime['model']} | {statistics.median(first):.0f} / {_p95(first):.0f} ms | "
                     f"{rtf:.3f} | {card} | {tensor} | {rows[0]['sample_rate']} Hz |")
    lines.extend(("", "## 逐条试听", "", "| 编号 | 文本 | Qwen3-TTS | Kokoro | MeloTTS |",
                  "| --- | --- | --- | --- | --- |"))
    relative = Path(os.path.relpath(baselines, run)).as_posix()
    for row in qwen_rows:
        sample = row["id"]
        lines.append(f"| {sample} | {row['text']} | [试听]({row['file']}) | "
                     f"[试听]({relative}/kokoro/{sample}.wav) | [试听]({relative}/melo/{sample}.wav) |")
    lines.extend(("", "[逐句指标](qwen.jsonl) · [运行环境](qwen-runtime.json)"))
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run.resolve() / "summary.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.run)
    else:
        bench.measure(args.run, "qwen", args.device, False, load=load)


if __name__ == "__main__":
    main()
