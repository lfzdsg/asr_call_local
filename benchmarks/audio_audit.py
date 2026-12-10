"""Audit the existing audio path with one small set of local recordings."""

import argparse
import itertools
import json
import sys
import wave
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import soxr
import webrtcvad

from voice_core.audio import BLOCK_MS, PlaybackBuffer, block_frames, wave_format, wave_frames
from voice_core.audio_device import DeviceOutput
from voice_core.local_models import VitsSpeech, ZipformerASR
from voice_core.protocol import AudioDelta, AudioFormat
from voice_core.turns import SpeechTurns


RAW_RATE = 48_000
ASR_RATE = 16_000
VAD_MODE = 3
VAD_FLOOR_DB = -40
VAD_ONSET = 4
ROOT = Path(__file__).resolve().parent.parent
ZIPFORMER = ROOT / "models/sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
VITS = ROOT / "models/vits-icefall-zh-aishell3"
TTS_TEXT = {
    "short": "先把重要文件复制到另一个位置，再打开备份确认能读取。",
    "dialogue": "好，我只讲第一步。照片和工作资料优先，先选出那些你怕丢的文件。",
    "mixed": "这次备份一共占用三点五个 GB，完成后检查最后一个文件。",
}


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)


def _pcm16(samples: np.ndarray) -> bytes:
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class ResamplerTap:
    """Keep the exact float blocks returned by the existing Zipformer resampler."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self.chunks: list[np.ndarray] = []

    def clear(self) -> None:
        self._stream.clear()
        self.chunks.clear()

    def resample_chunk(self, samples: np.ndarray, *, last: bool = False) -> np.ndarray:
        result = self._stream.resample_chunk(samples, last=last)
        if result.size:
            self.chunks.append(result.copy())
        return result

    def samples(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype="float32")


def _recognize(asr: ZipformerASR, blocks) -> str:
    asr.start()
    for pcm in blocks:
        asr.accept(pcm)
    return asr.finish()


def _vad_segments(frames, *, floor_db: float = VAD_FLOOR_DB, silence_frames: int = 30):
    # These are the live launcher settings. The WAV demo deliberately has different settings.
    vad = webrtcvad.Vad(VAD_MODE)
    turns = SpeechTurns(onset=VAD_ONSET, silence=silence_frames)
    threshold = (32768 * 10 ** (floor_db / 20)) ** 2
    pending = []
    for frame in frames:
        signal = np.frombuffer(frame.pcm, dtype="<i2").astype("float32")
        is_voice = vad.is_speech(frame.pcm.ljust(1920, b"\0"), RAW_RATE) and np.mean(signal * signal) >= threshold
        status = turns.accept(frame, bool(is_voice))
        if status is None:
            continue
        pending.extend(status.frames)
        if status.ended:
            yield pending, "VAD"
            pending = []
    if pending:
        yield pending, "EOF"


def audit_inputs(run: Path, recordings: list[dict]) -> list[dict]:
    live = ZipformerASR(ZIPFORMER, RAW_RATE)
    # This standalone tap has no effect on the regular application.
    tap = ResamplerTap(live._resampler)
    live._resampler = tap
    reference_asr = ZipformerASR(ZIPFORMER, ASR_RATE)
    results = []
    for entry in recordings:
        sample = entry["id"]
        with wave.open(str(run / entry["file"]), "rb") as wav:
            if wave_format(wav) != AudioFormat(RAW_RATE) or wav.getnframes() != entry["frames"]:
                raise ValueError(f"Unexpected WAV format or sample count: {sample}")
            frames = list(wave_frames(wav))
        raw_pcm = b"".join(frame.pcm for frame in frames)
        raw = np.frombuffer(raw_pcm, dtype="<i2").astype("float32") / 32768

        current_text = _recognize(live, (frame.pcm for frame in frames))
        current = tap.samples()
        hq = soxr.resample(raw, RAW_RATE, ASR_RATE, quality="HQ")
        _write_wav(run / "resampled" / f"{sample}-LQ16.wav", _pcm16(current), ASR_RATE)
        np.save(run / "resampled" / f"{sample}-LQ16-float.npy", current, allow_pickle=False)
        hq_bytes = _pcm16(hq)
        _write_wav(run / "resampled" / f"{sample}-HQ16.wav", hq_bytes, ASR_RATE)
        block_size = block_frames(AudioFormat(ASR_RATE)) * 2
        hq_text = _recognize(reference_asr, (hq_bytes[i:i + block_size] for i in range(0, len(hq_bytes), block_size)))

        segments = []
        for index, (blocks, end_reason) in enumerate(_vad_segments(frames), 1):
            label = f"{sample}-{index:02}"
            text = _recognize(live, (frame.pcm for frame in blocks))
            _write_wav(run / "vad" / f"{label}-input48.wav", b"".join(item.pcm for item in blocks), RAW_RATE)
            _write_wav(run / "vad" / f"{label}-asr16.wav", _pcm16(tap.samples()), ASR_RATE)
            first, last = blocks[0], blocks[-1]
            segments.append({"id": label, "from_s": first.sequence * BLOCK_MS / 1000,
                             "to_s": last.sequence * BLOCK_MS / 1000 + len(last.pcm) / (2 * RAW_RATE),
                             "end_reason": end_reason, "text": text})

        results.append({"id": sample, "reference": entry["reference"], "duration_s": len(raw) / RAW_RATE,
                        "capture_blocks": len(frames), "clipped_samples": int(np.count_nonzero(np.abs(raw) >= 32767 / 32768)),
                        "peak_dbfs": round(20 * np.log10(max(1e-8, float(np.max(np.abs(raw))))), 1),
                        "resample_expected_samples": round(len(raw) * ASR_RATE / RAW_RATE),
                        "lq_samples": len(current), "hq_samples": len(hq), "full_lq": current_text,
                        "full_hq": hq_text, "vad": segments})
        print(f"{sample}: VAD {len(segments)} 段，完整录音 LQ「{current_text}」，HQ「{hq_text}」", flush=True)
    return results


def _verify_render(pcm: bytes) -> dict:
    """Feed the exact TTS PCM through the existing queue with varying callback sizes."""
    clock = 0.0
    playback = PlaybackBuffer(AudioFormat(RAW_RATE), clock=lambda: clock)
    playback.start("audit")
    rendered = bytearray()
    position = 0
    gaps = 0
    sealed = False
    for size in itertools.cycle((441, 997, 512)):
        while position < len(pcm):
            end = min(position + 1920, len(pcm))
            if end - position > playback.available_frames * 2:
                break
            playback.enqueue(AudioDelta("audit", pcm[position:end]))
            position = end
        if position == len(pcm) and not sealed:
            playback.finish("audit")
            sealed = True
        output = bytearray(size * 2)
        frames = playback.render(memoryview(output), now=clock, play_at=clock)
        rendered.extend(output[:frames * 2])
        if frames < size and len(rendered) < len(pcm):
            gaps += size - frames
        clock += size / RAW_RATE
        if playback.poll_finished() is not None:
            break
        if clock > len(pcm) / (2 * RAW_RATE) + 1:
            raise RuntimeError("Playback buffer did not drain on the simulated clock.")
    return {"byte_exact": rendered == pcm, "inserted_silence_before_end_frames": gaps}


def audit_tts(run: Path) -> list[dict]:
    tts = VitsSpeech(VITS, RAW_RATE)
    output = []
    for name, text in TTS_TEXT.items():
        # Use the configured production engine before its PCM16 conversion and output resampling.
        generated = tts._tts.generate(text, sid=0, speed=1.0)
        native = np.asarray(generated.samples, dtype="float32")
        if native.size == 0:
            raise ValueError(f"VITS returned empty audio for {name}")
        rate = generated.sample_rate
        native_path = run / "tts" / "native" / f"{name}.wav"
        _write_wav(native_path, _pcm16(native), rate)
        np.save(native_path.with_suffix(".npy"), native, allow_pickle=False)
        fitted = soxr.resample(native, rate, RAW_RATE) if rate != RAW_RATE else native
        pcm = _pcm16(fitted)
        _write_wav(run / "tts" / "playback48" / f"{name}.wav", pcm, RAW_RATE)
        output.append({"id": name, "text": text, "native_rate": rate, "native_samples": len(native),
                       "playback_samples": len(fitted), "native_peak": round(float(np.max(np.abs(native))), 5),
                       "native_clipped_samples": int(np.count_nonzero(np.abs(native) >= 1)),
                       "playback_clipped_samples": int(np.count_nonzero(np.abs(fitted) >= 1)),
                       **_verify_render(pcm)})
    return output


def _device_probe() -> dict:
    playback = PlaybackBuffer(AudioFormat(RAW_RATE))
    playback.start("silence")
    playback.enqueue(AudioDelta("silence", bytes(RAW_RATE * 2 // 5)))
    playback.finish("silence")
    with DeviceOutput(playback) as output:
        deadline = monotonic() + 4
        while output.active and monotonic() < deadline:
            if finished := playback.poll_finished():
                return {"estimated_ms": finished[1], "device_underruns": output.underflows}
            sleep(0.005)
    raise RuntimeError("Device did not acknowledge the 200 ms silent playback probe.")


def _gate_probe(run: Path, recordings: list[dict]) -> None:
    """Change one VAD setting at a time on the two affected recordings."""
    asr = ZipformerASR(ZIPFORMER, RAW_RATE)
    variants = {"current": (-40, 30), "floor-46db": (-46, 30), "tail-900ms": (-40, 45)}
    results = []
    for entry in recordings:
        sample = entry["id"]
        if sample not in {"quiet", "contrast"}:
            continue
        with wave.open(str(run / entry["file"]), "rb") as wav:
            frames = list(wave_frames(wav))
        for name, (floor, silence) in variants.items():
            clips = []
            for index, (blocks, ending) in enumerate(_vad_segments(frames, floor_db=floor, silence_frames=silence), 1):
                text = _recognize(asr, (frame.pcm for frame in blocks))
                if name != "current":
                    path = run / "vad_probes" / f"{sample}-{name}-{index}.wav"
                    _write_wav(path, b"".join(frame.pcm for frame in blocks), RAW_RATE)
                clips.append({"from_s": blocks[0].sequence * BLOCK_MS / 1000,
                              "to_s": blocks[-1].sequence * BLOCK_MS / 1000 + len(blocks[-1].pcm) / (2 * RAW_RATE),
                              "end_reason": ending, "text": text})
            results.append({"id": sample, "variant": name, "floor_dbfs": floor,
                            "silence_ms": silence * BLOCK_MS, "segments": clips})
            print(f"{sample} / {name}: " + " / ".join(clip["text"] or "（空）" for clip in clips), flush=True)
    (run / "gate_probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def _summary(run: Path, audit: dict) -> None:
    lines = ["# 第一阶段音频审计", "", "| 样本 | 完整 LQ 16 kHz | 高质量 16 kHz 参考 | 实际 VAD 分段转写 |",
             "| --- | --- | --- | --- |"]
    for item in audit["inputs"]:
        voiced = " / ".join(f"{part['text'] or '空'}（{part['from_s']:.2f}–{part['to_s']:.2f} s）"
                            for part in item["vad"])
        lines.append(f"| {item['id']} | {item['full_lq']} | {item['full_hq']} | {voiced or '未触发'} |")
    lines.extend(("", "## 合成与播放", ""))
    for item in audit["tts"]:
        lines.append(f"- {item['id']}：原生 {item['native_rate']} Hz，48 kHz 播放缓冲逐字节一致："
                     f"{item['byte_exact']}，播放前削波样本：{item['playback_clipped_samples']}。")
    if device := audit.get("device"):
        lines.append(f"- Windows 实际输出已做 200 ms 静音试播。设备计时与欠载结果：`{device}`。")
    lines.extend(("", "音频审计使用采样窗口中的录音、现有 Zipformer 与 VITS。设备试播未做物理回采。",
                  "VAD 目录的 16 kHz WAV 保存重采样后语音，识别器内部补入的解码静音未附加到该文件。", ""))
    (run / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device-probe", action="store_true", help="Play 200 ms of silence on the default output.")
    parser.add_argument("--gate-probe", action="store_true", help="Only run focused VAD controls on quiet and contrast.")
    args = parser.parse_args()
    try:
        recordings = [json.loads(line) for line in (args.run / "recordings.jsonl").read_text(encoding="utf-8").splitlines()]
        if not 5 <= len(recordings) <= 10:
            raise ValueError("Phase one requires 5 to 10 recorded samples.")
        if args.gate_probe:
            _gate_probe(args.run, recordings)
            return 0
        audit = {"inputs": audit_inputs(args.run, recordings), "tts": audit_tts(args.run)}
        if args.device_probe:
            try:
                audit["device"] = _device_probe()
            except Exception as exc:
                audit["device"] = {"error": str(exc)}
        (args.run / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        _summary(args.run, audit)
        print(f"审计结果：{args.run.resolve() / 'summary.md'}", flush=True)
    except (OSError, RuntimeError, ValueError, wave.Error) as exc:
        print(f"音频审计失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
