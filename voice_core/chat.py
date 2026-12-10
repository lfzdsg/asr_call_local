"""Run the local voice cascade with a microphone or timed WAV replay."""

import argparse
import asyncio
import logging
import os
import sys
import wave
from collections.abc import AsyncGenerator, Callable
import webbrowser
from contextlib import AsyncExitStack, aclosing, closing
from pathlib import Path
from threading import BoundedSemaphore, Event
from time import monotonic, monotonic_ns

from .audio import PlaybackBuffer, block_frames, wave_format, wave_frames
from .audio_device import DeviceOutput, capture_frames, sounddevice_module
from .cascade import CascadeSession, Message
from .agent import OpenCode
from .agent_adapter import adapter_names, connect_adapter
from .local_tasks import disk_request
from .local_models import ChatCompletions, Qwen3ASR, SenseVoiceASR, VitsSpeech, ZipformerASR
from .protocol import (
    AudioFormat, AudioFrame, BackendEvent, FinishReason, InputTranscript, ResponseFinished, ResponseStarted,
    TextChannel, TextDelta,
)
from .session import SessionController, Turn
from .streaming_tts import FasterQwenSpeech
from .turns import SpeechTurns
from .voice_history import playback_history
from .workbench import Hub, Scope, runtime_hub, serve
from .workspace import candidate as workspace_candidate


_LOG = logging.getLogger(__name__)
_MODELS = Path(__file__).resolve().parent.parent / "models"
_ASR_DIRS = {
    "nano": "Fun-ASR-Nano-2512-hf",
    "qwen3": "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
    "qwen3-fp32": "sherpa-onnx-qwen3-asr-0.6B-fp32",
    "sensevoice": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
    "zipformer": "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16",
}
_TTS_DIRS = {"faster-qwen": "Qwen3-TTS-12Hz-0.6B-CustomVoice", "vits": "vits-icefall-zh-aishell3"}


async def microphone_frames(audio_format: AudioFormat, device: int | None) -> AsyncGenerator[AudioFrame, None]:
    loop = asyncio.get_running_loop()
    captured: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=24)
    slots = BoundedSemaphore(captured.maxsize)
    stopped = Event()

    def read() -> None:
        with closing(capture_frames(audio_format, None, device=device)) as source:
            for frame in source:
                if stopped.is_set():
                    return
                if not slots.acquire(blocking=False):
                    raise BufferError("Audio processing fell behind the microphone. Input was interrupted.")
                loop.call_soon_threadsafe(captured.put_nowait, frame)

    worker = asyncio.create_task(asyncio.to_thread(read))
    ready = False
    incoming = None
    try:
        while True:
            incoming = asyncio.create_task(captured.get())
            await asyncio.wait((worker, incoming), return_when=asyncio.FIRST_COMPLETED)
            if worker.done():
                await worker
                return
            frame = incoming.result()
            slots.release()
            if not ready:
                ready = True
                _LOG.info("Microphone ready (%s Hz)", audio_format.sample_rate)
                print("麦克风已就绪，请戴耳机并直接说话。按 Ctrl+C 退出。", flush=True)
            yield frame
    finally:
        stopped.set()
        if incoming is not None:
            incoming.cancel()
            await asyncio.gather(incoming, return_exceptions=True)
        await asyncio.gather(worker, return_exceptions=True)


async def replay_frames(recording: wave.Wave_read) -> AsyncGenerator[AudioFrame, None]:
    loop = asyncio.get_running_loop()
    origin = loop.time()
    origin_ns = monotonic_ns()
    first = None
    for frame in wave_frames(recording):
        if first is None:
            first = frame.captured_ns
        await asyncio.sleep(max(0.0, origin + (frame.captured_ns - first) / 1e9 - loop.time()))
        yield AudioFrame(frame.pcm, frame.sequence, origin_ns + frame.captured_ns - first)


def recent_history(turns: tuple[Turn, ...]) -> tuple[Message, ...]:
    history = []
    for turn in turns[-6:]:
        if turn.transcript is None or not turn.transcript.final or not turn.transcript.text:
            continue
        if disk_request(turn.transcript.text) or workspace_candidate(turn.transcript.text):
            continue  # Local disk results never enter later chat-model prompts.
        history.append(Message("user", turn.transcript.text))
        response = turn.response
        if response is None:
            continue
        if answer := response.answer.text.strip():
            history.append(Message("assistant", answer))
    return tuple(history)


class Console:
    def __init__(self) -> None:
        self._answer_line = False

    def newline(self) -> None:
        if self._answer_line:
            print(flush=True)
            self._answer_line = False

    def interrupted(self) -> None:
        self.newline()
        print("[已打断]", flush=True)

    def event(self, event: BackendEvent) -> None:
        if isinstance(event, InputTranscript) and event.final and event.text:
            self.newline()
            print(f"你：{event.text}", flush=True)
        elif isinstance(event, TextDelta) and event.channel is TextChannel.SPOKEN:
            self.newline()
            print(f"口播：{event.text}", flush=True)
        elif isinstance(event, TextDelta) and event.channel is TextChannel.ANSWER:
            if not self._answer_line:
                print("正文：", end="", flush=True)
                self._answer_line = True
            print(event.text, end="", flush=True)
        elif isinstance(event, ResponseFinished):
            self.newline()
            if event.error:
                print(f"回复失败：{event.error}", file=sys.stderr, flush=True)


async def run_conversation(
    source: AsyncGenerator[AudioFrame, None],
    detect_speech: Callable[[AudioFrame], bool],
    backend: CascadeSession,
    playback: PlaybackBuffer,
    output_active: Callable[[], bool],
    *,
    diagnostics: bool = False,
    onset: int = 2,
    barge_onset: int | None = None,
    barge_filter: Callable[[AudioFrame], bool] | None = None,
    merge_pending_ms: int = 0,
    submit_grace_ms: int = 0,
    voice_context: bool = False,
    cut_output: Callable[[], None] | None = None,
    workbench: Hub | None = None,
) -> tuple[Turn, ...]:
    """Keep control state on this task while device reads and generation run separately."""
    controller = SessionController(playback)
    build_history = playback_history if voice_context else recent_history
    detector = SpeechTurns(onset=onset, pre_roll=max(10, barge_onset or 0))
    console = Console()
    current_turn = 0
    owners: dict[int, str] = {}
    response_turns: dict[str, int] = {}
    awaiting_reply = False
    input_ended = False
    last_voice_end = None
    last_voice_at = float('-inf')
    latency_start = None
    input_rate = backend.capabilities.input_format.sample_rate
    input_frame_bytes = backend.capabilities.input_format.bytes_per_frame
    prefix_limit = input_rate * input_frame_bytes * 16
    captured = bytearray()
    merged_away = set()
    last_commit = None  # (turn, workbench session, capture timestamp, PCM)
    submit_gate = None  # (deadline in capture time, release event)
    voice_capture_ns = None

    async with aclosing(source), aclosing(backend.events()) as events:
        incoming = asyncio.create_task(anext(source, None))
        outgoing = asyncio.create_task(anext(events))
        try:
            while output_active():
                if not input_ended and incoming.done():
                    frame = incoming.result()
                    if frame is None:
                        input_ended = True
                        if submit_gate is not None:
                            submit_gate[1].set()
                            submit_gate = None
                        if detector.active:
                            if diagnostics and last_voice_end is not None:
                                latency_start = last_voice_end, monotonic()
                            await backend.commit_turn(current_turn)
                            awaiting_reply = True
                    else:
                        incoming = asyncio.create_task(anext(source, None))
                        is_voice = detect_speech(frame)
                        if is_voice:
                            last_voice_at = monotonic()
                        gate = None
                        if barge_onset is not None and not detector.active and controller.turns:
                            prior = controller.turns[-1].response
                            if prior is not None and prior.playback_pending and playback.is_playing(prior.response_id):
                                gate = barge_onset
                                if is_voice and barge_filter is not None:
                                    is_voice = barge_filter(frame)
                        if diagnostics and is_voice:
                            last_voice_end = (frame.captured_ns / 1e9
                                              + len(frame.pcm) / input_frame_bytes / input_rate)
                        if is_voice:
                            voice_capture_ns = frame.captured_ns
                        audio = detector.accept(frame, is_voice, onset=gate)
                        if audio is not None:
                            if audio.started:
                                current_turn += 1
                                if diagnostics:
                                    _LOG.info("Turn %s speech started", current_turn)
                                latency_start = None
                                prior_turn = controller.turns[-1] if controller.turns else None
                                prior = prior_turn.response if prior_turn else None
                                cid = workbench.active if workbench else None
                                prefix = b""
                                if (last_commit is not None and prior_turn is not None and awaiting_reply
                                        and prior is None and not (prior_turn.transcript and prior_turn.transcript.final)):
                                    prev_id, prev_cid, prev_ns, prev_pcm = last_commit
                                    elapsed_ns = frame.captured_ns - prev_ns
                                    if (prev_id == prior_turn.turn_id and prev_cid == cid
                                            and 0 <= elapsed_ns <= merge_pending_ms * 1_000_000):
                                        prefix = prev_pcm
                                        merged_away.add(prev_id)
                                last_commit = None
                                submit_gate = None  # The superseded reply is cancelled by start_turn.
                                captured.clear()
                                was_playing = prior is not None and prior.playback_pending
                                interruption = controller.start_turn(current_turn)
                                if interruption is not None:
                                    if was_playing and cut_output is not None:
                                        cut_output()
                                    console.interrupted()
                                    if diagnostics:
                                        _LOG.info("Interrupted %s, estimated played audio %s ms",
                                                  interruption.response_id, interruption.played_ms)
                                    await backend.interrupt(interruption)
                                if cid:
                                    owners[current_turn] = cid
                                    workbench.event(cid, current_turn, "start")
                                    if interruption:
                                        if (previous := response_turns.get(interruption.response_id)) in owners:
                                            workbench.event(owners[previous], previous, "end", state="cancelled")
                                    elif current_turn - 1 in owners and detector.active:
                                        # Interrupted before a reply ID existed.
                                        prior_turn = controller.turns[-2] if len(controller.turns) > 1 else None
                                        if prior_turn is not None and prior_turn.interrupted and prior_turn.response is None:
                                            workbench.event(owners[current_turn - 1], current_turn - 1, "end", state="cancelled")
                                history = build_history(tuple(t for t in controller.turns
                                                               if not cid or owners.get(t.turn_id) == cid))
                                context = Scope(workbench, cid, current_turn) if cid else None
                                backend.start_turn(current_turn, history, context=context)
                                if prefix:
                                    captured.extend(prefix)
                                    await backend.push_audio(AudioFrame(prefix, frame.sequence, frame.captured_ns))
                                    if diagnostics:
                                        _LOG.info("ASR continuation turn=%s merged=%s prefix_ms=%d",
                                                  current_turn, prev_id, len(prefix) * 1000 // (input_rate * input_frame_bytes))
                                awaiting_reply = False
                            for block in audio.frames:
                                if merge_pending_ms and len(captured) <= prefix_limit:
                                    captured.extend(block.pcm)
                                await backend.push_audio(block)
                            if audio.ended:
                                if diagnostics and last_voice_end is not None:
                                    latency_start = last_voice_end, monotonic()
                                    _LOG.info("latency turn=%s endpoint_ms=%.0f",
                                              current_turn, (latency_start[1] - latency_start[0]) * 1000)
                                if 0 < len(captured) <= prefix_limit:
                                    last_commit = current_turn, owners.get(current_turn), frame.captured_ns, bytes(captured)
                                captured.clear()
                                if submit_grace_ms:
                                    release = asyncio.Event()
                                    submit_gate = frame.captured_ns + submit_grace_ms * 1_000_000, release
                                    await backend.commit_turn(current_turn, release=release)
                                else:
                                    await backend.commit_turn(current_turn)
                                awaiting_reply = True
                        if (submit_gate is not None and not detector.active
                                and frame.captured_ns >= submit_gate[0]
                                and (voice_capture_ns is None or frame.captured_ns - voice_capture_ns >= 100_000_000)):
                            submit_gate[1].set()
                            submit_gate = None

                waiting_for_playback = False
                if outgoing.done():
                    event = outgoing.result()
                    try:
                        applied = not (isinstance(event, InputTranscript) and event.turn_id in merged_away) and controller.apply(event)
                    except BufferError:
                        # Keep this audio event in order and continue listening for an interruption.
                        waiting_for_playback = True
                    else:
                        outgoing = asyncio.create_task(anext(events))
                        if applied:
                            if (last_commit and isinstance(event, InputTranscript)
                                    and event.final and event.turn_id == last_commit[0]):
                                last_commit = None
                            console.event(event)
                            if workbench:
                                if isinstance(event, InputTranscript) and event.final and event.turn_id in owners:
                                    workbench.event(owners[event.turn_id], event.turn_id,
                                                    "input" if event.text else "end",
                                                    text=event.text, state="empty")
                                elif isinstance(event, ResponseStarted):
                                    response_turns[event.response_id] = event.turn_id
                                elif isinstance(event, (TextDelta, ResponseFinished)):
                                    tid = response_turns.get(event.response_id)
                                    if tid in owners:
                                        if isinstance(event, TextDelta):
                                            workbench.event(owners[tid], tid,
                                                            "answer" if event.channel is TextChannel.ANSWER else "spoken",
                                                            text=event.text)
                                        else:
                                            workbench.event(owners[tid], tid, "end", state=event.reason.name.lower())
                                            if event.error:
                                                workbench.event(owners[tid], tid, "error", text=event.error)
                            if isinstance(event, ResponseFinished) or (
                                isinstance(event, InputTranscript) and event.final
                                and event.turn_id == current_turn and not event.text
                            ):
                                awaiting_reply = False
                                if diagnostics and isinstance(event, InputTranscript):
                                    _LOG.info("Turn %s discarded: no transcription", current_turn)

                if latency_start is not None and controller.turns:
                    response = controller.turns[-1].response
                    play_at = playback.first_play_at(response.response_id) if response else None
                    if play_at is not None and play_at <= monotonic():
                        _LOG.info("latency turn=%s last_voice_to_dac_ms=%.0f commit_to_dac_ms=%.0f",
                                  current_turn, (play_at - latency_start[0]) * 1000,
                                  (play_at - latency_start[1]) * 1000)
                        latency_start = None

                if finished := playback.poll_finished():
                    controller.playback_finished(*finished)

                response = controller.turns[-1].response if controller.turns else None
                if (not input_ended and not awaiting_reply and not detector.active
                        and not incoming.done() and monotonic() - last_voice_at >= 0.3
                        and (response is None or not response.playback_pending)):
                    pending = workbench.take_text() if workbench else None
                    if pending:
                        cid, text = pending
                        current_turn += 1
                        last_commit = None
                        owners[current_turn] = cid
                        controller.start_turn(current_turn)
                        history = build_history(tuple(t for t in controller.turns if owners.get(t.turn_id) == cid))
                        backend.start_text(current_turn, text, history, context=Scope(workbench, cid, current_turn))
                        workbench.event(cid, current_turn, "input", text=text)
                        awaiting_reply = True
                    else:
                        cid = workbench.active if workbench else None
                        notice = Scope(workbench, cid, current_turn + 1) if cid else None
                        if backend.announce_background(current_turn + 1, context=notice):
                            current_turn += 1
                            if cid:
                                owners[current_turn] = cid
                                workbench.event(cid, current_turn, "start")
                            controller.start_turn(current_turn)
                            awaiting_reply = True

                if input_ended and not awaiting_reply:
                    if response is None or not response.playback_pending:
                        return controller.turns
                waiting = [] if waiting_for_playback else [outgoing]
                if not input_ended:
                    waiting.append(incoming)
                if waiting:
                    await asyncio.wait(waiting, timeout=0.01, return_when=asyncio.FIRST_COMPLETED)
                else:
                    await asyncio.sleep(0.01)

            raise RuntimeError("Audio output stopped during the conversation.")
        finally:
            controller.interrupt_current()
            console.newline()
            incoming.cancel()
            outgoing.cancel()
            await asyncio.gather(incoming, outgoing, return_exceptions=True)
            await backend.close()


async def _chat(args: argparse.Namespace, audio_format: AudioFormat, source: AsyncGenerator[AudioFrame, None]) -> None:
    workbench = runtime_hub.get() if args.workbench else None
    if workbench:
        workbench.set_status("starting", "正在加载本地语音识别模型…")
    import numpy as np
    import webrtcvad

    if audio_format.channels != 1 or audio_format.sample_rate not in (8000, 16000, 32000, 48000):
        raise ValueError("Input must be mono PCM16 at 8000, 16000, 32000 or 48000 Hz.")
    if not -90 <= args.mic_floor_db <= 0:
        raise ValueError("Microphone floor must be between -90 and 0 dBFS.")
    vad = webrtcvad.Vad(args.vad_mode)
    block_bytes = block_frames(audio_format) * audio_format.bytes_per_frame
    floor_power = (32768 * 10 ** (args.mic_floor_db / 20)) ** 2

    barge_floor = min(0, args.mic_floor_db + args.barge_in_boost_db)
    barge_power = (32768 * 10 ** (barge_floor / 20)) ** 2

    def above_floor(frame: AudioFrame, threshold: float) -> bool:
        samples = np.frombuffer(frame.pcm, dtype="<i2").astype("float32")
        return bool(np.mean(samples * samples) >= threshold)

    def detect(frame: AudioFrame) -> bool:
        voice = vad.is_speech(frame.pcm.ljust(block_bytes, b"\0"), audio_format.sample_rate)
        if not voice or args.wav:
            return voice
        return above_floor(frame, floor_power)

    output_format = AudioFormat(args.output_rate)
    playback = PlaybackBuffer(output_format, capacity_ms=2000 if args.tts == "faster-qwen" else 200)
    asr_dir = args.asr_dir or _MODELS / _ASR_DIRS[args.asr]
    hotwords = args.asr_hotword if args.asr_hotword is not None else ["WebRTC VAD", "SenseVoice"]
    text_model = None if args.agent_adapter else ChatCompletions(args.llm_url, args.model, os.environ.get("VOICE_LLM_API_KEY"))
    tts_dir = args.tts_dir or _MODELS / _TTS_DIRS[args.tts]
    speech = (FasterQwenSpeech(tts_dir, output_format.sample_rate, args.tts_voice)
              if args.tts == "faster-qwen" else VitsSpeech(tts_dir, output_format.sample_rate, speaker=args.speaker))
    async with AsyncExitStack() as stack:
        if args.asr == "nano":
            from .nano_asr import NanoASR
            if workbench:
                workbench.set_status("starting", "正在加载 Fun-ASR-Nano（GPU）…")
            print("正在加载 Fun-ASR-Nano（GPU，语音识别仅在本机运行）。", flush=True)
            recognizer = NanoASR(asr_dir, audio_format.sample_rate, hotwords)
            stack.callback(recognizer.close)
            _LOG.info("asr_ready model=fun-asr-nano device=cuda")
        elif args.asr in ("qwen3", "qwen3-fp32"):
            fp32 = args.asr == "qwen3-fp32"
            precision = "FP32" if fp32 else "INT8"
            if workbench:
                workbench.set_status("starting", f"正在加载 Qwen3-ASR（CPU {precision}）…")
            print(f"正在加载 Qwen3-ASR 0.6B（CPU {precision}，本机语音识别）。", flush=True)
            recognizer = Qwen3ASR(asr_dir, audio_format.sample_rate, hotwords, fp32=fp32)
            _LOG.info("asr_ready model=qwen3-asr-0.6b-%s device=cpu", precision.lower())
        elif args.asr == "sensevoice":
            recognizer = SenseVoiceASR(asr_dir, audio_format.sample_rate)
        else:
            recognizer = ZipformerASR(asr_dir, audio_format.sample_rate)
        if text_model is not None:
            await stack.enter_async_context(text_model)
        adapter = None
        agent = None
        agents = {}
        agent_for = None
        if args.workbench and workbench is None:
            workbench = Hub()
            url = stack.enter_context(serve(workbench))
            print(f"本机语音工作台：{url}", flush=True)
            await asyncio.to_thread(webbrowser.open, url)
        if args.agent == "opencode" or args.agent_adapter:
            if workbench:
                workbench.set_default_workspace(str(args.agent_workspace.resolve()))
            import httpx

            auth = None
            if password := os.environ.get("OPENCODE_SERVER_PASSWORD"):
                auth = (os.environ.get("OPENCODE_SERVER_USERNAME", "opencode"), password)
            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{args.opencode_port}", auth=auth, trust_env=False))
            def build_agent(cid):
                if cid not in agents:
                    agents[cid] = OpenCode(client, args.agent_workspace,
                                          lambda message: print(f"\n[后台] {message}", flush=True))
                    stack.push_async_callback(agents[cid].close)
                return agents[cid]

            if args.agent_adapter:
                adapter = connect_adapter(args.agent_adapter, client)
                stack.push_async_callback(adapter.close)
            elif workbench:
                agent_for = build_agent
            else:
                agent = build_agent("console")
        backend = CascadeSession(recognizer, text_model, speech, audio_format, output_format,
                                 diagnostics=args.diagnostics, agent=agent, agent_for=agent_for,
                                 adapter=adapter, workspace=args.agent_workspace.resolve(),
                                 voice_prompt=args.voice_prompt, voice_context=args.voice_context,
                                 rewrite_fallback=args.legacy_spoken_rewrite)
        try:
            if args.tts == "faster-qwen":
                if workbench:
                    workbench.set_status("starting", "正在预热 Qwen3-TTS，并捕获 CUDA Graph…")
                print("正在加载 Qwen3-TTS 并捕获 CUDA Graph。", flush=True)
                started = monotonic()
                await backend.warmup()
                _LOG.info("tts_ready model=faster-qwen warmup_ms=%.0f", (monotonic() - started) * 1000)
            with DeviceOutput(playback, args.output_device) as output:
                if workbench:
                    workbench.set_status("ready", "语音已就绪 · 可以说话或发送文字")
                print("开始回放输入 WAV。" if args.wav else "正在读取麦克风。", flush=True)
                turns = await run_conversation(source, detect, backend, playback, lambda: output.active,
                                               diagnostics=args.diagnostics, onset=2 if args.wav else 4,
                                               merge_pending_ms=(1000 if not args.wav and hasattr(recognizer, "finish_job") else 0),
                                               submit_grace_ms=(400 if not args.wav and hasattr(recognizer, "finish_job") else 0),
                                               voice_context=args.voice_context,
                                               barge_onset=args.barge_in_ms // 20 if not args.wav and args.barge_in_ms else None,
                                               barge_filter=lambda frame: above_floor(frame, barge_power),
                                               cut_output=output.cut, workbench=workbench)
                if args.wav and not any(turn.transcript and turn.transcript.text for turn in turns):
                    raise RuntimeError("No speech was recognized in the WAV.")
                if args.wav and any(turn.response and turn.response.finish_reason is FinishReason.FAILED for turn in turns):
                    raise RuntimeError("One or more replies failed during WAV replay.")
        finally:
            await backend.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", choices=_ASR_DIRS, default="sensevoice")
    parser.add_argument("--voice-prompt", action="store_true", help="Use the conversational voice system prompt.")
    parser.add_argument("--voice-context", action="store_true", help="Use playback-aware conversation history.")
    parser.add_argument("--legacy-spoken-rewrite", action="store_true", help="Allow a second LLM request if speech formatting fails.")
    parser.add_argument("--tts", choices=_TTS_DIRS, default="faster-qwen")
    parser.add_argument("--asr-hotword", action="append", help="Nano or Qwen3-ASR hotword; repeat to add more.")
    parser.add_argument("--asr-dir", type=Path, help="Override the ASR model directory.")
    parser.add_argument("--tts-dir", type=Path, help="Override the TTS model directory.")
    parser.add_argument("--tts-voice", default="Vivian", help="Qwen3-TTS preset voice.")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8080/v1", help="Chat Completions base URL.")
    parser.add_argument("--model", default="local", help="Model identifier exposed by the text endpoint.")
    parser.add_argument("--workbench", action="store_true",
                        help="Open the local browser workbench with separate conversation contexts.")
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--agent-adapter", choices=adapter_names(), help="Use the agent directly for every ordinary turn.")
    engines.add_argument("--agent", choices=("opencode",), help="Enable explicit OpenCode background tasks.")
    parser.add_argument("--opencode-port", type=int, default=4096, choices=range(1, 65536),
                        metavar="PORT", help="Loopback OpenCode V1 server port.")
    parser.add_argument("--agent-workspace", type=Path, default=Path.cwd(),
                        help="Directory OpenCode can inspect; defaults to the current directory.")
    parser.add_argument("--wav", type=Path, help="Replay a mono PCM16 WAV instead of opening the microphone.")
    parser.add_argument("--input-device", type=int)
    parser.add_argument("--output-device", type=int)
    parser.add_argument("--input-rate", type=int, default=48_000, choices=(8000, 16000, 32000, 48000))
    parser.add_argument("--output-rate", type=int, default=48_000)
    parser.add_argument("--vad-mode", type=int, default=2, choices=range(4))
    parser.add_argument("--mic-floor-db", type=float, default=-40, help="Minimum live speech level in dBFS.")
    parser.add_argument("--barge-in-ms", type=int, choices=range(80, 401, 20),
                        metavar="80..400", help="Consecutive speech required during audible TTS, in 20 ms steps.")
    parser.add_argument("--barge-in-boost-db", type=int, choices=range(0, 19), default=0,
                        metavar="0..18", help="Additional RMS threshold during audible TTS.")
    parser.add_argument("--speaker", type=int, default=0)
    parser.add_argument("--diagnostics", action="store_true", help="Log audio milestones and estimated first-audio time.")
    args = parser.parse_args(argv)
    if args.diagnostics and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    try:
        sounddevice = sounddevice_module()
        try:
            if args.wav:
                with wave.open(str(args.wav), "rb") as recording:
                    asyncio.run(_chat(args, wave_format(recording), replay_frames(recording)))
            else:
                audio_format = AudioFormat(args.input_rate)
                asyncio.run(_chat(args, audio_format, microphone_frames(audio_format, args.input_device)))
        except sounddevice.PortAudioError as exc:
            raise RuntimeError(str(exc)) from exc
    except ImportError as exc:
        _LOG.error("Voice dependency missing: %s", exc)
        print(f"缺少语音依赖：{exc}。运行 python -m pip install -r requirements-voice.txt", file=sys.stderr)
        return 1
    except (BufferError, EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        _LOG.error("Voice session stopped: %s", exc)
        print(f"语音会话停止：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
