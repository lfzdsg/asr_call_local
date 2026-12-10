"""Optional PortAudio adapter. File and model tests do not need sounddevice."""

from collections.abc import Iterator
from itertools import count
from time import monotonic, monotonic_ns

from .audio import PlaybackBuffer, block_frames
from .protocol import AudioFormat, AudioFrame


def sounddevice_module():
    try:
        import sounddevice
    except ImportError as exc:
        raise RuntimeError("Install audio support with: python -m pip install sounddevice") from exc
    return sounddevice


def capture_frames(
    audio_format: AudioFormat,
    sample_frames: int | None,
    *,
    device: int | None = None,
) -> Iterator[AudioFrame]:
    """Read finite or continuous audio. Run blocking reads on a capture worker."""
    if sample_frames is not None and sample_frames <= 0:
        raise ValueError("Recording must contain at least one PCM frame.")

    block_size = block_frames(audio_format)
    rate = audio_format.sample_rate
    sounddevice = sounddevice_module()
    with sounddevice.RawInputStream(
        samplerate=rate, channels=audio_format.channels, dtype="int16", device=device, latency="low",
    ) as stream:
        started_ns = None
        positions = count(0, block_size) if sample_frames is None else range(0, sample_frames, block_size)
        for sequence, position in enumerate(positions):
            frames = block_size if sample_frames is None else min(block_size, sample_frames - position)
            data, overflow = stream.read(frames)
            if overflow:
                raise BufferError("Microphone input overflowed. The recording has an audio gap.")
            if started_ns is None:
                started_ns = monotonic_ns() - frames * 1_000_000_000 // rate
            yield AudioFrame(bytes(data), sequence, started_ns + position * 1_000_000_000 // rate)


class DeviceOutput:
    """Render PCM on the device callback and expose stream health to the caller."""

    def __init__(self, playback: PlaybackBuffer, device: int | None = None) -> None:
        self._playback = playback
        self.underflows = 0
        audio_format = playback.format
        self._stream = sounddevice_module().RawOutputStream(
            samplerate=audio_format.sample_rate,
            channels=audio_format.channels,
            dtype="int16",
            device=device,
            latency="low",
            callback=self._callback,
        )

    @property
    def active(self) -> bool:
        return self._stream.active

    def cut(self) -> None:
        """Discard PCM already submitted to PortAudio and resume with an empty buffer."""
        self._stream.abort()
        self._stream.start()

    def __enter__(self):
        try:
            self._stream.start()
        except BaseException:
            self._stream.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        # Closing an active PortAudio stream discards buffers still queued at the device.
        self._stream.close()

    def _callback(self, outdata, frames, time_info, status) -> None:
        if status.output_underflow:
            self.underflows += 1
        now = monotonic()
        delay = max(0.0, time_info.outputBufferDacTime - time_info.currentTime)
        self._playback.render(memoryview(outdata).cast("B"), now=now, play_at=now + delay)
