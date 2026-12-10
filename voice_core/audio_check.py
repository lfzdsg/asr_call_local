"""Run audio checks without starting a model: python -m voice_core.audio_check."""

import argparse
import math
import sys
import wave
from contextlib import closing
from pathlib import Path
from time import sleep

from .audio import PlaybackBuffer, wave_format, wave_frames
from .audio_device import DeviceOutput, capture_frames, sounddevice_module
from .protocol import AudioDelta, AudioFormat, FinishReason, ResponseFinished, ResponseStarted
from .session import SessionController


def _inspect(path: Path) -> None:
    with wave.open(str(path), "rb") as recording:
        audio_format = wave_format(recording)
        blocks = sum(1 for _ in wave_frames(recording))
        duration = recording.getnframes() / audio_format.sample_rate
    print(f"PCM16, {audio_format.sample_rate} Hz, {audio_format.channels} channel(s), "
          f"{duration:.3f} s, {blocks} blocks")


def _record(path: Path, seconds: float, rate: int, device: int | None) -> None:
    audio_format = AudioFormat(rate)
    sample_frames = round(seconds * rate)
    if sample_frames < 1:
        raise ValueError("Recording duration is shorter than one PCM frame.")
    if path.exists():
        raise FileExistsError(f"Recording already exists: {path}")

    with closing(capture_frames(audio_format, sample_frames, device=device)) as frames:
        first = next(frames)
        with path.open("xb") as file:
            with wave.open(file, "wb") as recording:
                recording.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                recording.writeframesraw(first.pcm)
                for frame in frames:
                    recording.writeframesraw(frame.pcm)
    _inspect(path)


def _play(path: Path, device: int | None, stop_after: float | None) -> None:
    response_id = "audio-check"
    with wave.open(str(path), "rb") as recording:
        audio_format = wave_format(recording)
        frames = wave_frames(recording)
        first = next(frames, None)
        if first is None:
            print("WAV contains no audio.")
            return

        playback = PlaybackBuffer(audio_format)
        session = SessionController(playback)
        session.start_turn(1)
        session.apply(ResponseStarted(1, response_id))
        session.apply(AudioDelta(response_id, first.pcm))
        with DeviceOutput(playback, device) as output:
            pending = next(frames, None)
            sealed = False
            while output.active:
                finished = playback.poll_finished()
                if finished is not None:
                    session.playback_finished(*finished)
                    action, played_ms = "Played", finished[1]
                    break

                if stop_after is not None and playback.played_ms >= stop_after * 1000:
                    session.interrupt_current()
                    action, played_ms = "Stopped at", playback.played_ms
                    break

                if pending is not None:
                    samples = len(pending.pcm) // audio_format.bytes_per_frame
                    if samples <= playback.available_frames:
                        session.apply(AudioDelta(response_id, pending.pcm))
                        pending = next(frames, None)
                        continue
                elif not sealed:
                    session.apply(ResponseFinished(response_id, FinishReason.COMPLETED))
                    sealed = True
                sleep(0.004)
            else:
                raise RuntimeError("Output device stopped before playback completed.")
        print(f"{action} approximately {played_ms} ms. Device underruns: {output.underflows}.")


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Duration must be a positive number of seconds.")
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="List PortAudio devices and their indices.")
    inspect = commands.add_parser("inspect", help="Read and validate a PCM16 WAV without opening a device.")
    inspect.add_argument("wav", type=Path)
    record = commands.add_parser("record", help="Record the selected microphone to a new mono WAV file.")
    record.add_argument("wav", type=Path)
    record.add_argument("--seconds", type=_positive_seconds, default=3.0)
    record.add_argument("--rate", type=int, default=48_000)
    record.add_argument("--device", type=int)
    play = commands.add_parser("play", help="Stream a PCM16 WAV to the selected output device.")
    play.add_argument("wav", type=Path)
    play.add_argument("--device", type=int)
    play.add_argument("--stop-after", type=_positive_seconds, help="Interrupt after this many seconds of played audio.")
    args = parser.parse_args()

    try:
        if args.command == "inspect":
            _inspect(args.wav)
        else:
            sounddevice = sounddevice_module()
            try:
                if args.command == "devices":
                    print(sounddevice.query_devices() or "No audio devices found.")
                elif args.command == "record":
                    _record(args.wav, args.seconds, args.rate, args.device)
                else:
                    _play(args.wav, args.device, args.stop_after)
            except sounddevice.PortAudioError as exc:
                raise RuntimeError(str(exc)) from exc
    except (BufferError, EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        print(f"Audio check failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
