"""Benchmark the native Kokoro and MeloTTS pipelines on the fixed TTS texts."""

import argparse
import json
import os
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

from . import tts_compare as bench
from .asr_compare import MIB, ROOT, _p95, _read_jsonl


def _torch_runtime(device):
    os.environ["HF_HOME"] = str(ROOT / "models" / "_hub-cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(421)
    use_cuda = device == "cuda"
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires CUDA for --device cuda.")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def memory():
        if not use_cuda:
            return {}
        return {
            "torch_allocated_mib": torch.cuda.memory_allocated() / MIB,
            "torch_reserved_mib": torch.cuda.memory_reserved() / MIB,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        }

    config = {"device": torch.cuda.get_device_name() if use_cuda else "CPU",
              "runtime": f"PyTorch {torch.__version__} FP32", "speed": 1.0}
    return torch, memory, config


def _revision(directory):
    return (directory / "benchmark-revision.txt").read_text(encoding="utf-8-sig").strip()


def _load_kokoro(device):
    torch, memory, config = _torch_runtime(device)
    from kokoro import KModel, KPipeline

    directory = ROOT / "models" / "Kokoro-82M-v1.1-zh"
    repo = "hexgrad/Kokoro-82M-v1.1-zh"
    english = KPipeline(lang_code="a", repo_id=repo, model=False)

    def english_phonemes(text):
        return " ".join(result.phonemes for result in english(text) if result.phonemes)

    model = KModel(repo_id=repo, config=str(directory / "config.json"),
                   model=str(directory / "kokoro-v1_1-zh.pth")).to(device).eval()
    pipeline = KPipeline(lang_code="z", repo_id=repo, model=model, en_callable=english_phonemes)
    voice = torch.load(directory / "voices" / "zf_001.pt", map_location="cpu", weights_only=True)

    def generate(text):
        for result in pipeline(text, voice=voice, speed=1.0):
            yield result.audio.detach().cpu().float().numpy().reshape(-1), 24000

    return generate, memory, {**config, "model": "Kokoro-82M v1.1-zh", "voice": "zf_001",
                              "source": repo, "model_revision": _revision(directory),
                              "kokoro_version": version("kokoro"), "misaki_version": version("misaki"),
                              "output_mode": "完整文本片段"}


def _load_melo(device):
    os.environ["NLTK_DATA"] = str(ROOT / "models" / "_hub-cache" / "nltk")
    _, memory, config = _torch_runtime(device)
    source = ROOT / ".bench-venvs" / "melo-src"
    sys.path.insert(0, str(source))
    from melo.api import TTS

    directory = ROOT / "models" / "MeloTTS-Chinese"
    model = TTS(language="ZH", device=device, config_path=str(directory / "config.json"),
                ckpt_path=str(directory / "checkpoint.pth"))
    voice = model.hps.data.spk2id["ZH"]

    def generate(text):
        yield model.tts_to_file(text, voice, speed=1.0, quiet=True), model.hps.data.sampling_rate

    return generate, memory, {**config, "model": "MeloTTS-Chinese", "voice": f"ZH ({voice})",
                              "source": "myshell-ai/MeloTTS-Chinese", "model_revision": _revision(directory),
                              "bert_revision": _revision(ROOT / "models" / "MeloTTS-BERT"),
                              "output_mode": "整条返回"}


LOADERS = {"kokoro": _load_kokoro, "melo": _load_melo}


def summarize(run):
    lines = ["# Kokoro-82M 和 MeloTTS 试听对照", "",
             "沿用原基准的 10 条文本、预热和加权 RTF 口径，两款模型分别运行。"
             "从提交文本到首个非空音频块的时间包含文本前端。Kokoro 以文本片段为单位返回，MeloTTS 整条返回。"
             "WAV 保留原生采样率和音量。", "",
             "| 模型 | 设备 | 首段 p50 / p95 | 加权 RTF | 整卡常驻 / 峰值 | PyTorch 保留常驻 / 峰值 | WAV |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    results = []
    for key in LOADERS:
        rows = _read_jsonl(run / f"{key}.jsonl")
        if [(row["id"], row["category"], row["text"]) for row in rows] != list(bench.SAMPLES):
            raise ValueError(f"{key} does not contain the ten fixed benchmark texts.")
        data = json.loads((run / f"{key}-runtime.json").read_text(encoding="utf-8"))
        times = [row["first_chunk_ms"] for row in rows]
        rtf = sum(row["total_ms"] for row in rows) / (1000 * sum(row["audio_s"] for row in rows))
        card, tensor = "—", "—"
        resident = data["card_resident_after_warmup_mib"]
        peak = data["card_peak_mib"]
        if data["torch_run"]:
            if resident is not None and peak is not None:
                card = f"{resident:.0f} / {peak:.0f} MiB"
            tensor = (f"{data['torch_after_warmup']['torch_reserved_mib']:.0f} / "
                      f"{data['torch_run']['torch_peak_reserved_mib']:.0f} MiB")
        lines.append(f"| {data['model']} | {data['device']} | {statistics.median(times):.0f} / {_p95(times):.0f} ms | "
                     f"{rtf:.3f} | {card} | {tensor} | {rows[0]['sample_rate']} Hz |")
        results.append(rows)
    lines.extend(("", "## 逐条试听", "", "01–02 听中文连读，03–04 听中英切换，05–06 听数字与单位，"
                  "07–10 听停顿、疑问和语气。", "",
                  "| 编号 | 文本 | Kokoro | MeloTTS |", "| --- | --- | --- | --- |"))
    for kokoro, melo in zip(*results, strict=True):
        lines.append(f"| {kokoro['id']} | {kokoro['text']} | [试听]({kokoro['file']}) | [试听]({melo['file']}) |")
    lines.extend(("", "[Kokoro 逐句指标](kokoro.jsonl) · [运行环境](kokoro-runtime.json) · "
                  "[MeloTTS 逐句指标](melo.jsonl) · [运行环境](melo-runtime.json)"))
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run.resolve() / "summary.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=LOADERS)
    action.add_argument("--summary", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.summary:
        summarize(args.run)
    else:
        bench.measure(args.run, args.model, args.device, True, load=LOADERS[args.model])


if __name__ == "__main__":
    main()
