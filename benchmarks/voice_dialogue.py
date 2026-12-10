"""Compare voice conversation variants on fixed transcripts and export a blind review packet."""

import argparse
import asyncio
import csv
from contextlib import AsyncExitStack, aclosing
from contextvars import ContextVar
from dataclasses import dataclass, replace
import json
import logging
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import wave

from voice_core import quickstart
from voice_core.cascade import CascadeSession
from voice_core.chat import recent_history
from voice_core.local_models import ChatCompletions
from voice_core.opencode_adapter import OpenCodeAdapter
from voice_core.protocol import AudioDelta, AudioFormat, ResponseFinished, SpokenSegmentFinished, TextChannel, TextDelta
from voice_core.session import SessionController
from voice_core.streaming_tts import FasterQwenSpeech
from voice_core.voice_history import playback_history


CASES = Path(__file__).with_name("voice_dialogue_cases.jsonl")
FORMAT = AudioFormat(48_000)
ACTIVE_TIMINGS = ContextVar("voice_dialogue_timings", default=None)


@dataclass(frozen=True)
class Variant:
    name: str
    voice_prompt: bool = False
    voice_context: bool = False
    alternate_model: bool = False


VARIANTS = {v.name: v for v in (Variant("A"), Variant("B", True), Variant("C", True, True), Variant("D", True, True, True))}


class FixtureModel:
    async def stream(self, messages):
        await asyncio.sleep(0)
        if messages[0].content.startswith(("Write a brief", "把给出的回答改写")):
            yield "先做一小步。"
            return
        if len(messages[-1].content) % 3 == 0:
            yield "当然可以。先做一小步。做完了再接下一步。"
            return
        yield "<spe"
        yield "ech>先做一小步。做完了再接下一步。</speech>"
        yield "这里是固定的模拟正文，仅用于验证管线和产物。"


class FixtureSpeech:
    def stream_pcm(self, text):
        yield bytes(FORMAT.sample_rate * FORMAT.bytes_per_frame // 10)


class CapturePlayback:
    """Capture PCM without claiming a DAC measurement. Interruptions use a scripted boundary."""

    def __init__(self):
        self.pcm = bytearray()
        self.played_ms = 0

    def start(self, response_id):
        self.pcm.clear()
        self.played_ms = 0

    def enqueue(self, chunk):
        self.pcm.extend(chunk.pcm)

    def finish(self, response_id):
        pass

    def stop(self, response_id):
        return self.played_ms


class ModelTimings(logging.Handler):
    def emit(self, record):
        timings = ACTIVE_TIMINGS.get()
        if timings is not None and record.msg == "latency turn=%s llm_first_delta_ms=%.0f":
            timings["first_model_delta_ms"] = round(record.args[1], 2)


async def play_case(case, variant, speech, text_model, adapter, audio_dir, legacy_rewrite):
    playback = CapturePlayback()
    controller = SessionController(playback)
    history = playback_history if variant.voice_context else recent_history
    backend = CascadeSession(None, text_model, speech, FORMAT, FORMAT, diagnostics=True,
                             adapter=adapter, voice_prompt=variant.voice_prompt, voice_context=variant.voice_context,
                             rewrite_fallback=legacy_rewrite)
    records = []
    try:
        async with aclosing(backend.events()) as events:
            for index, user_text in enumerate(case["turns"], 1):
                scheduled_cut = case.get("interrupt_after_turn") == index - 1
                interrupted = controller.start_turn(index)
                if interrupted:
                    await backend.interrupt(interrupted)
                playback.pcm.clear()
                context = history(controller.turns)
                timings = {"first_model_delta_ms": None}
                started = perf_counter()
                token = ACTIVE_TIMINGS.set(timings)
                try:
                    backend.start_text(index, user_text, context)
                finally:
                    ACTIVE_TIMINGS.reset(token)
                first_pcm = speech_ready = None
                cut = False
                async with asyncio.timeout(180):
                    async for event in events:
                        if not controller.apply(event):
                            continue
                        elapsed = (perf_counter() - started) * 1000
                        if isinstance(event, TextDelta) and event.channel is TextChannel.SPOKEN and speech_ready is None:
                            speech_ready = round(elapsed, 2)
                        if isinstance(event, AudioDelta) and first_pcm is None:
                            first_pcm = round(elapsed, 2)
                        if scheduled_cut and isinstance(event, SpokenSegmentFinished):
                            playback.played_ms = event.end_ms
                            if interruption := controller.interrupt_current():
                                await backend.interrupt(interruption)
                            cut = True
                            break
                        if isinstance(event, ResponseFinished):
                            controller.playback_finished(event.response_id, len(playback.pcm) * 1000
                                                         // (FORMAT.sample_rate * FORMAT.bytes_per_frame))
                            break
                response = controller.turns[-1].response
                audio_path = None
                if audio_dir and playback.pcm:
                    audio_path = audio_dir / f"{case['id']}-{variant.name}-{index}.wav"
                    with wave.open(str(audio_path), "wb") as recording:
                        recording.setparams((1, 2, FORMAT.sample_rate, 0, "NONE", "not compressed"))
                        recording.writeframes(playback.pcm)
                records.append({
                    "user": user_text, "spoken": response.spoken.text, "written": response.answer.text,
                    "cut": cut, "played_text_fixture": response.played_text if cut else None,
                    "status": response.finish_reason.value if response.finish_reason else None,
                    "error": response.error, **timings,
                    "speech_text_ready_ms": speech_ready, "first_pcm_from_final_text_ms": first_pcm,
                    "reply_or_cut_ms": round(elapsed, 2), "wav": audio_path.name if audio_path else None,
                })
    finally:
        await backend.close()
    return {"id": case["id"], "category": case["category"], "criterion": case["criterion"],
            "variant": variant.name, "turns": records}


def write_outputs(output, records, metadata):
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shuffled = list(records)
    Random(metadata["blind_seed"]).shuffle(shuffled)
    labels = {}
    with (output / "blind.md").open("w", encoding="utf-8") as review, \
            (output / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as ratings:
        review.write("# 语音对话盲测\n\n按样本编号在 ratings.csv 评 1–5 分。听口播，正文用于核对事实。中断轮仅把完整播出的片段算作已听到。\n")
        writer = csv.writer(ratings)
        writer.writerow(["sample", "naturalness", "context", "relevance", "accuracy", "length", "coherence",
                         "repetition_or_fillers", "notes"])
        for index, item in enumerate(shuffled, 1):
            label = f"样本 {index:03d}"
            labels[label] = {"scenario": item["id"], "variant": item["variant"]}
            writer.writerow([label])
            review.write(f"\n## {label} · {item['category']}\n\n观察点　{item['criterion']}\n")
            for turn_index, turn in enumerate(item["turns"], 1):
                review.write(f"\n用户　{turn['user']}\n\n口播　{turn['spoken'] or '（无）'}\n\n正文\n\n{turn['written']}\n")
                if turn["cut"]:
                    review.write(f"\n模拟打断前已播　{turn['played_text_fixture'] or '（无完整句）'}\n")
                if turn["wav"]:
                    public = f"blind-{index:03d}-{turn_index}.wav"
                    source = output / "audio" / turn["wav"]
                    (output / "audio" / public).write_bytes(source.read_bytes())
                    review.write(f"\n[试听](audio/{public})\n")
    (output / "unblind.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
        writer = csv.writer(summary)
        writer.writerow(["variant", "turns", "failed", "no_speech", "filler_opening", "exact_user_echo", "median_spoken_chars",
                         "metric", "n", "p50_ms", "p95_ms"])
        for variant in metadata["variants"]:
            turns = [turn for row in records if row["variant"] == variant for turn in row["turns"]]
            if not turns:
                continue
            spoken = [turn["spoken"].strip() for turn in turns]
            failures = sum(turn["status"] == "failed" for turn in turns)
            fillers = sum(s.startswith(("当然可以", "没问题", "以下是", "好的，")) for s in spoken)
            echoes = sum(s.rstrip("。！？") == turn["user"].strip().rstrip("。！？") for s, turn in zip(spoken, turns))
            base = [variant, len(turns), failures, spoken.count(""), fillers, echoes, median(map(len, spoken))]
            for metric in ("first_model_delta_ms", "speech_text_ready_ms", "first_pcm_from_final_text_ms", "reply_or_cut_ms"):
                values = sorted(turn[metric] for turn in turns if turn[metric] is not None)
                writer.writerow(base + [metric, len(values), median(values) if values else "",
                                        values[(len(values) * 95 + 99) // 100 - 1] if values else ""])


async def run(args, cases, variants):
    output = args.output.resolve()
    settings = quickstart.load_settings()
    records = []
    timing = ModelTimings()
    logger = logging.getLogger("voice_core.cascade")
    logger.addHandler(timing)
    logger.setLevel(logging.INFO)
    audio_dir = output / "audio" if args.tts == "qwen" else None
    if args.backend != "fixture":
        quickstart.prepare_api(replace(settings, llm="deepseek", agent=False))
    output.mkdir(parents=True, exist_ok=False)
    speech = FixtureSpeech()
    if audio_dir:
        audio_dir.mkdir()
        speech = FasterQwenSpeech(quickstart.ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-CustomVoice",
                                 FORMAT.sample_rate, args.voice or settings.voice)
        await asyncio.to_thread(speech.warmup)
    metadata = {"backend": args.backend, "tts": args.tts, "voice": args.voice or settings.voice,
                "variants": [variant.name for variant in variants], "scenarios": len(cases), "jobs": args.jobs,
                "model_abc": args.model, "model_d": args.alternate_model, "thinking": "disabled",
                "legacy_spoken_rewrite": args.legacy_spoken_rewrite,
                "blind_seed": args.seed, "timing_origin": "final transcript submitted, no physical DAC or ASR",
                "interruption": "first complete synthesized segment, playback estimated by a fixture"}
    try:
        with (output / "transcripts.jsonl").open("w", encoding="utf-8", buffering=1) as transcript:
            for variant in variants:
                model = args.alternate_model if variant.alternate_model else args.model
                async with AsyncExitStack() as stack:
                    client = None
                    text_model = FixtureModel()
                    if args.backend == "deepseek":
                        text_model = await stack.enter_async_context(ChatCompletions(
                            "https://api.deepseek.com", model, os.environ["DEEPSEEK_API_KEY"]))
                    elif args.backend == "opencode":
                        import httpx

                        port = stack.enter_context(quickstart.managed_agent(replace(settings, deepseek_model=model)))
                        client = await stack.enter_async_context(httpx.AsyncClient(
                            base_url=f"http://127.0.0.1:{port}", trust_env=False,
                            auth=(os.environ["OPENCODE_SERVER_USERNAME"], os.environ["OPENCODE_SERVER_PASSWORD"])))
                    async def one_case(case):
                        adapter = OpenCodeAdapter(client) if client else None
                        try:
                            return await play_case(case, variant, speech, text_model, adapter, audio_dir,
                                                   args.legacy_spoken_rewrite)
                        finally:
                            if adapter:
                                await adapter.close()
                    for start in range(0, len(cases), args.jobs):
                        async with asyncio.TaskGroup() as batch:
                            tasks = [batch.create_task(one_case(case)) for case in cases[start:start + args.jobs]]
                        for task in tasks:
                            result = task.result()
                            records.append(result)
                            transcript.write(json.dumps(result, ensure_ascii=False) + "\n")
                            print(variant.name, result["id"], [turn["status"] for turn in result["turns"]], flush=True)
                            errors = [turn["error"] for turn in result["turns"] if turn["status"] == "failed"]
                            if errors and all(errors):
                                print("Failed turns:", " | ".join(errors), flush=True)
                            if any(error and ("401 Unauthorized" in error or "403 Forbidden" in error) for error in errors):
                                raise RuntimeError("DeepSeek authentication failed. Check the saved credential.")
    finally:
        write_outputs(output, records, metadata)
        logger.removeHandler(timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("fixture", "deepseek", "opencode"), default="fixture")
    parser.add_argument("--tts", choices=("fixture", "qwen"), default="fixture")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=tuple(VARIANTS))
    parser.add_argument("--case", action="append", help="Scenario ID, repeatable. Default is all 50.")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--alternate-model", default="deepseek-v4-pro")
    parser.add_argument("--voice")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1, help="Parallel scenarios per variant.")
    parser.add_argument("--legacy-spoken-rewrite", action="store_true",
                        help="Allow two-call fallback consistently across direct API variants.")
    parser.add_argument("--seed", type=int, default=8246)
    args = parser.parse_args()
    if args.tts == "qwen" and args.jobs != 1:
        parser.error("Qwen3-TTS requires --jobs 1 so its CUDA Graph is never used concurrently.")
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cases) < 50 or len({case["id"] for case in cases}) != len(cases):
        parser.error("Expected at least 50 unique scenario IDs.")
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown scenario IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    asyncio.run(run(args, cases, [VARIANTS[variant] for variant in dict.fromkeys(args.variants)]))


if __name__ == "__main__":
    main()
