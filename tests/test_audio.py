import io
import unittest
import wave
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from voice_core.audio import PlaybackBuffer, wave_format, wave_frames
from voice_core.audio_device import DeviceOutput, capture_frames
from voice_core.protocol import AudioDelta, AudioFormat, FinishReason, Interruption, ResponseFinished, ResponseStarted
from voice_core.session import SessionController


def wave_file(pcm: bytes, *, rate: int = 16_000, channels: int = 1, width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as recording:
        recording.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        recording.writeframes(pcm)
    return buffer.getvalue()


class WaveInputTests(unittest.TestCase):
    def test_multiple_blocks_and_short_tail_preserve_samples_and_timestamps(self) -> None:
        pcm = b"\x01\x00\x02\x00" * 925
        with wave.open(io.BytesIO(wave_file(pcm, rate=44_100, channels=2))) as recording:
            self.assertEqual(wave_format(recording), AudioFormat(44_100, 2))
            first, tail = wave_frames(recording)

        self.assertEqual(len(first.pcm), 882 * 4)
        self.assertEqual(first.captured_ns, 0)
        self.assertEqual(tail.captured_ns, 20_000_000)
        self.assertEqual(tail.sequence, 1)
        self.assertEqual(first.pcm + tail.pcm, pcm)

    def test_rejects_incompatible_width_and_truncated_pcm(self) -> None:
        with wave.open(io.BytesIO(wave_file(b"\x80" * 20, width=1))) as recording:
            with self.assertRaisesRegex(ValueError, "16-bit"):
                list(wave_frames(recording))

        truncated = wave_file(b"\x01\x00" * 400)[:-2]
        with wave.open(io.BytesIO(truncated)) as recording:
            with self.assertRaisesRegex(ValueError, "shorter"):
                list(wave_frames(recording))


class PlaybackBufferTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 0.0
        self.playback = PlaybackBuffer(AudioFormat(1000), capacity_ms=200, clock=lambda: self.now)

    def render(self, frames: int, *, play_at: float) -> tuple[int, bytes]:
        output = bytearray(b"\xff\xff" * frames)
        rendered = self.playback.render(memoryview(output), now=self.now, play_at=play_at)
        return rendered, bytes(output)

    def test_backpressure_can_be_retried_without_losing_or_reordering_audio(self) -> None:
        self.playback.start("r1")
        first = b"\x01\x00" * 160
        second = b"\x02\x00" * 80
        self.playback.enqueue(AudioDelta("r1", first))
        with self.assertRaises(BufferError):
            self.playback.enqueue(AudioDelta("r1", second))
        self.assertEqual(self.playback.available_frames, 40)

        self.assertEqual(self.render(80, play_at=0.125), (80, first[:160]))
        self.playback.enqueue(AudioDelta("r1", second))
        self.assertEqual(self.render(180, play_at=0.205), (160, first[160:] + second + bytes(40)))

    def test_completion_waits_for_device_and_is_reported_once(self) -> None:
        self.playback.start("r1")
        self.playback.enqueue(AudioDelta("r1", b"\x01\x00" * 50))
        self.playback.finish("r1")
        self.assertIsNone(self.playback.poll_finished())
        self.render(100, play_at=0.125)
        self.now = 0.150
        self.assertIsNone(self.playback.poll_finished())
        self.now = 0.180
        self.assertEqual(self.playback.poll_finished(), ("r1", 50))
        self.assertIsNone(self.playback.poll_finished())

    def test_playing_follows_the_dac_through_a_silent_gap(self) -> None:
        self.playback.start("r1")
        self.playback.enqueue(AudioDelta("r1", b"\x01\x00" * 20))
        self.render(20, play_at=0.125)
        self.assertFalse(self.playback.is_playing("r1"))
        self.now = 0.130
        self.assertTrue(self.playback.is_playing("r1"))
        self.now = 0.180
        self.assertFalse(self.playback.is_playing("r1"))
        self.assertIsNone(self.playback.poll_finished())

    def test_session_cut_preserves_played_position_and_rejects_old_pcm(self) -> None:
        session = SessionController(self.playback)
        session.start_turn(1)
        session.apply(ResponseStarted(1, "r1"))
        session.apply(AudioDelta("r1", b"\x01\x00" * 180))
        self.render(100, play_at=0.250)
        self.now = 0.3125

        self.assertEqual(self.playback.played_ms, 62)
        self.assertEqual(session.start_turn(2), Interruption("r1", 62, True))
        self.assertEqual(self.render(20, play_at=0.375), (0, bytes(40)))
        self.assertFalse(session.apply(AudioDelta("r1", b"\x03\x00")))
        with self.assertRaisesRegex(ValueError, "inactive or sealed"):
            self.playback.enqueue(AudioDelta("r1", b"\x03\x00"))

        session.apply(ResponseStarted(2, "r2"))
        session.apply(AudioDelta("r2", b"\x02\x00"))
        self.assertEqual(self.render(2, play_at=0.375), (1, b"\x02\x00\x00\x00"))
        session.apply(ResponseFinished("r2", FinishReason.COMPLETED))
        self.now = 0.4
        self.assertTrue(session.playback_finished(*self.playback.poll_finished()))

    def test_text_only_response_does_not_claim_the_player(self) -> None:
        session = SessionController(self.playback)
        session.start_turn(1)
        session.apply(ResponseStarted(1, "r1"))
        session.apply(ResponseFinished("r1", FinishReason.COMPLETED))
        session.start_turn(2)
        session.apply(ResponseStarted(2, "r2"))
        self.assertTrue(session.apply(AudioDelta("r2", b"\x02\x00")))


class DeviceAdapterTests(unittest.TestCase):
    def test_capture_has_a_short_final_block_and_surfaces_device_overflow(self) -> None:
        class Input:
            overflow = False

            def read(self, frames):
                return b"\x01\x00" * frames, self.overflow

        stream = Input()

        @contextmanager
        def open_input(**settings):
            self.assertEqual(settings["samplerate"], 1000)
            self.assertEqual(settings["device"], 4)
            yield stream

        device = SimpleNamespace(RawInputStream=open_input)
        with patch("voice_core.audio_device.sounddevice_module", return_value=device):
            first, tail = capture_frames(AudioFormat(1000), 27, device=4)
            self.assertEqual((len(first.pcm), len(tail.pcm)), (40, 14))
            self.assertEqual(tail.captured_ns - first.captured_ns, 20_000_000)
            stream.overflow = True
            with self.assertRaisesRegex(BufferError, "audio gap"):
                next(capture_frames(AudioFormat(1000), 20, device=4))

    def test_output_callback_passes_pcm_and_dac_delay_to_buffer(self) -> None:
        now = 1.0
        playback = PlaybackBuffer(AudioFormat(1000), clock=lambda: now)
        playback.start("r1")
        playback.enqueue(AudioDelta("r1", b"\x01\x00" * 20))
        playback.finish("r1")

        class Output:
            active = False

            def __init__(self, callback, **settings):
                self.callback = callback

            def start(self):
                self.active = True

            def close(self):
                self.active = False

        device = SimpleNamespace(RawOutputStream=Output)
        with patch("voice_core.audio_device.sounddevice_module", return_value=device):
            with patch("voice_core.audio_device.monotonic", return_value=now):
                with DeviceOutput(playback) as output:
                    data = bytearray(50)
                    output._stream.callback(
                        data, 25,
                        SimpleNamespace(currentTime=12.0, outputBufferDacTime=12.125),
                        SimpleNamespace(output_underflow=True),
                    )
                    self.assertTrue(output.active)
                    self.assertEqual(output.underflows, 1)
                    self.assertEqual(data, b"\x01\x00" * 20 + bytes(10))
                    now = 1.125
                    self.assertIsNone(playback.poll_finished())
                    now = 1.150
                    self.assertEqual(playback.poll_finished(), ("r1", 20))
        self.assertFalse(output.active)
