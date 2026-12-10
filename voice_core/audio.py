"""PCM sources and bounded playback shared by probes and voice sessions."""

import wave
from collections import deque
from collections.abc import Callable, Iterator
from threading import Lock
from time import monotonic

from .protocol import AudioDelta, AudioFormat, AudioFrame


BLOCK_MS = 20
_SILENCE = memoryview(bytes(65_536))


def block_frames(audio_format: AudioFormat) -> int:
    return max(1, audio_format.sample_rate * BLOCK_MS // 1000)


def wave_format(recording: wave.Wave_read) -> AudioFormat:
    if recording.getsampwidth() != 2 or recording.getcomptype() != "NONE":
        raise ValueError("Expected an uncompressed 16-bit PCM WAV file.")
    return AudioFormat(recording.getframerate(), recording.getnchannels())


def wave_frames(recording: wave.Wave_read) -> Iterator[AudioFrame]:
    """Read sequential blocks with timestamps relative to the WAV timeline."""
    audio_format = wave_format(recording)
    frame_size = audio_format.bytes_per_frame
    size = block_frames(audio_format)
    position = recording.tell()
    end = recording.getnframes()
    for sequence in range((end - position + size - 1) // size):
        pcm = recording.readframes(size)
        frames, remainder = divmod(len(pcm), frame_size)
        if remainder or frames != min(size, end - position):
            raise ValueError("WAV data is shorter than declared in its header.")
        yield AudioFrame(pcm, sequence, position * 1_000_000_000 // audio_format.sample_rate)
        position += frames


class PlaybackBuffer:
    """One response at a time, with a bounded PCM queue and a device clock estimate.

    The producer may retry an enqueue rejected by BufferError once space opens.
    The output callback never waits for the producer lock. PCM already handed
    to the device can remain audible after the application drops its queue.
    """

    def __init__(
        self,
        audio_format: AudioFormat,
        *,
        capacity_ms: int = 200,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.format = audio_format
        self._frame_size = audio_format.bytes_per_frame
        self._rate = audio_format.sample_rate
        self._capacity_frames = self._rate * capacity_ms // 1000
        if self._capacity_frames < 1:
            raise ValueError("Playback capacity must hold at least one PCM frame.")

        self._clock = clock
        self._lock = Lock()
        self._chunks: deque[memoryview] = deque()
        self._scheduled: deque[tuple[float, int]] = deque()
        self._queued_frames = 0
        self._played_frames = 0
        self._first_play_at: float | None = None
        self._response_id: str | None = None
        self._sealed = False
        self._reported = False

    @property
    def available_frames(self) -> int:
        with self._lock:
            return self._capacity_frames - self._queued_frames

    @property
    def played_ms(self) -> int:
        with self._lock:
            return self._played_at(self._clock()) * 1000 // self._rate

    def first_play_at(self, response_id: str) -> float | None:
        with self._lock:
            return self._first_play_at if response_id == self._response_id else None

    def is_playing(self, response_id: str) -> bool:
        """Report whether this response has audio at the current DAC time."""
        with self._lock:
            if response_id != self._response_id:
                return False
            now = self._clock()
            self._played_at(now)
            return bool(self._scheduled and self._scheduled[0][0] <= now)

    def start(self, response_id: str) -> None:
        with self._lock:
            if self._response_id is not None and not self._reported:
                raise RuntimeError("Complete or stop the previous response before starting playback.")
            self._response_id = response_id
            self._played_frames = 0
            self._first_play_at = None
            self._sealed = False
            self._reported = False

    def enqueue(self, chunk: AudioDelta) -> None:
        frames, remainder = divmod(len(chunk.pcm), self._frame_size)
        if remainder:
            raise ValueError("Playback PCM must end on a frame boundary.")
        with self._lock:
            if chunk.response_id != self._response_id or self._sealed:
                raise ValueError("Audio belongs to an inactive or sealed response.")
            if self._queued_frames + frames > self._capacity_frames:
                raise BufferError("Playback buffer is full.")
            if frames:
                self._chunks.append(memoryview(chunk.pcm))
                self._queued_frames += frames

    def finish(self, response_id: str) -> None:
        with self._lock:
            if response_id == self._response_id:
                self._sealed = True

    def stop(self, response_id: str) -> int:
        with self._lock:
            if response_id != self._response_id:
                return 0
            self._played_frames = self._played_at(self._clock())
            self._chunks.clear()
            self._scheduled.clear()
            self._queued_frames = 0
            self._sealed = True
            self._reported = True
            return self._played_frames * 1000 // self._rate

    def poll_finished(self) -> tuple[str, int] | None:
        """Return one completion after the last scheduled sample reaches the DAC."""
        with self._lock:
            if self._response_id is None or self._reported or not self._sealed:
                return None
            played = self._played_at(self._clock())
            if self._queued_frames or self._scheduled:
                return None
            self._reported = True
            return self._response_id, played * 1000 // self._rate

    def render(self, output: memoryview, *, now: float, play_at: float) -> int:
        """Fill a device buffer and return the number of non-padding PCM frames."""
        size = len(output)
        if size % self._frame_size:
            raise ValueError("Device output buffer must contain complete PCM frames.")
        for offset in range(0, size, len(_SILENCE)):
            stop = min(size, offset + len(_SILENCE))
            output[offset:stop] = _SILENCE[:stop - offset]

        if not self._lock.acquire(blocking=False):
            return 0
        try:
            self._played_at(now)
            copied = 0
            while self._chunks and copied < size:
                chunk = self._chunks[0]
                count = min(size - copied, len(chunk))
                output[copied:copied + count] = chunk[:count]
                copied += count
                if count == len(chunk):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = chunk[count:]

            frames = copied // self._frame_size
            if frames:
                if self._first_play_at is None:
                    self._first_play_at = play_at
                self._queued_frames -= frames
                self._scheduled.append((play_at, frames))
            return frames
        finally:
            self._lock.release()

    def _played_at(self, now: float) -> int:
        while self._scheduled:
            start, frames = self._scheduled[0]
            if now < start + frames / self._rate:
                return self._played_frames + max(0, int((now - start) * self._rate))
            self._played_frames += frames
            self._scheduled.popleft()
        return self._played_frames
