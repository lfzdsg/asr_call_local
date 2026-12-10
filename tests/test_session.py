import asyncio
import unittest
from collections.abc import AsyncIterator

from voice_core.protocol import (
    AudioDelta,
    AudioFinished,
    AudioFormat,
    AudioFrame,
    BackendCapabilities,
    BackendEvent,
    BackendSession,
    FinishReason,
    InputTranscript,
    InterruptSupport,
    Interruption,
    InterruptionResult,
    ResponseFinished,
    ResponseStarted,
    TextChannel,
    TextDelta,
    TextFinished,
    TurnDetection,
)
from voice_core.session import SessionController


class FakePlayback:
    def __init__(self) -> None:
        self.queued: list[AudioDelta] = []
        self.finished: list[str] = []
        self.stopped: list[str] = []
        self.played_ms = 0

    def start(self, response_id: str) -> None:
        pass

    def enqueue(self, chunk: AudioDelta) -> None:
        self.queued.append(chunk)

    def finish(self, response_id: str) -> None:
        self.finished.append(response_id)

    def stop(self, response_id: str) -> int:
        self.stopped.append(response_id)
        self.queued = [chunk for chunk in self.queued if chunk.response_id != response_id]
        return self.played_ms


class FakeBackend:
    capabilities = BackendCapabilities(
        turn_detection=TurnDetection.APPLICATION,
        input_format=AudioFormat(16_000),
        output_format=AudioFormat(24_000),
        separate_answer_text=True,
        interrupt_support=InterruptSupport.TRUNCATE_CONTEXT,
    )

    def __init__(self) -> None:
        self.outgoing: asyncio.Queue[BackendEvent | None] = asyncio.Queue()
        self.input_audio: list[AudioFrame] = []
        self.committed_turns: list[int] = []
        self.interruptions: list[Interruption] = []
        self.interrupt_received = asyncio.Event()
        self.release_interrupt = asyncio.Event()

    async def push_audio(self, frame: AudioFrame) -> None:
        self.input_audio.append(frame)

    async def commit_turn(self, turn_id: int) -> None:
        self.committed_turns.append(turn_id)

    async def events(self) -> AsyncIterator[BackendEvent]:
        while (event := await self.outgoing.get()) is not None:
            yield event

    async def interrupt(self, request: Interruption) -> InterruptionResult:
        self.interruptions.append(request)
        self.interrupt_received.set()
        await self.release_interrupt.wait()
        return InterruptionResult(request.cancel_generation, context_truncated=True)

    async def close(self) -> None:
        self.outgoing.put_nowait(None)


class SessionControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.playback = FakePlayback()
        self.session = SessionController(self.playback)
        self.session.start_turn(1)
        self.assertTrue(self.session.apply(ResponseStarted(1, "r1")))

    def test_spoken_output_can_play_and_finish_before_full_answer(self) -> None:
        self.session.apply(TextDelta("r1", TextChannel.SPOKEN, "先清一下播放队列。"))
        self.session.apply(AudioDelta("r1", b"\x00\x01"))
        self.session.apply(TextFinished("r1", TextChannel.SPOKEN))
        self.session.apply(AudioFinished("r1"))
        self.assertFalse(self.session.apply(AudioDelta("r1", b"\x00\x02")))
        self.assertTrue(self.session.playback_finished("r1", played_ms=640))

        self.assertTrue(self.session.apply(TextDelta("r1", TextChannel.ANSWER, "1. 清空队列。")))
        self.session.apply(TextDelta("r1", TextChannel.ANSWER, "2. 检查回复编号。"))
        self.session.apply(TextFinished("r1", TextChannel.ANSWER))
        self.session.apply(ResponseFinished("r1", FinishReason.COMPLETED))

        response = self.session.turns[0].response
        self.assertEqual(response.answer.text, "1. 清空队列。2. 检查回复编号。")
        self.assertEqual(response.spoken.text, "先清一下播放队列。")
        self.assertTrue(response.answer.finished)
        self.assertTrue(response.spoken.finished)
        self.assertEqual(response.played_ms, 640)
        self.assertEqual(self.playback.finished, ["r1"])
        self.assertIsNone(self.session.start_turn(2))

    def test_interrupt_after_generation_finished_uses_played_position(self) -> None:
        self.session.apply(AudioDelta("r1", b"\x00\x01"))
        self.session.apply(ResponseFinished("r1", FinishReason.COMPLETED))
        self.playback.played_ms = 120

        self.assertEqual(self.session.start_turn(2), Interruption("r1", 120, False))
        self.assertEqual(self.playback.queued, [])
        self.assertEqual(self.playback.stopped, ["r1"])
        response = self.session.turns[0].response
        self.assertEqual(response.finish_reason, FinishReason.COMPLETED)
        self.assertTrue(response.interrupted)
        self.assertFalse(self.session.playback_finished("r1", played_ms=300))

    def test_interrupt_after_audio_drained_stops_only_remaining_generation(self) -> None:
        self.session.apply(AudioDelta("r1", b"\x00\x01"))
        self.session.apply(AudioFinished("r1"))
        self.session.playback_finished("r1", played_ms=200)

        self.assertEqual(self.session.interrupt_current(), Interruption("r1", 200, True))
        self.assertIsNone(self.session.interrupt_current())
        self.assertEqual(self.playback.stopped, [])
        self.assertFalse(self.session.apply(TextDelta("r1", TextChannel.ANSWER, "迟到的正文")))

    def test_ignore_late_response_start_and_duplicate_ids(self) -> None:
        self.session.start_turn(2)
        self.session.start_turn(3)
        self.assertIsNone(self.session.start_turn(2))
        self.assertFalse(self.session.apply(ResponseStarted(2, "r2")))
        self.assertFalse(self.session.apply(ResponseStarted(3, "r1")))
        self.assertTrue(self.session.apply(ResponseStarted(3, "r3")))
        self.assertFalse(self.session.apply(ResponseStarted(3, "r3")))
        self.assertEqual([turn.turn_id for turn in self.session.turns], [1, 2, 3])

    def test_interrupt_before_response_start_rejects_same_turn_reply(self) -> None:
        self.session.start_turn(2)
        self.assertIsNone(self.session.interrupt_current())
        self.assertFalse(self.session.apply(ResponseStarted(2, "r2")))

    def test_late_final_transcript_updates_only_its_own_turn(self) -> None:
        self.session.apply(InputTranscript(1, "怎么排"))
        self.session.start_turn(2)
        self.session.apply(InputTranscript(2, "请讲第二步"))
        self.assertTrue(self.session.apply(InputTranscript(1, "怎么排查残音？", final=True)))
        self.assertFalse(self.session.apply(InputTranscript(1, "迟来的临时结果")))

        first, second = self.session.turns
        self.assertEqual(first.transcript.text, "怎么排查残音？")
        self.assertTrue(first.transcript.final)
        self.assertEqual(second.transcript.text, "请讲第二步")

    def test_backend_failure_stops_playback_and_preserves_partial_text(self) -> None:
        self.session.apply(TextDelta("r1", TextChannel.ANSWER, "先检查播放队列。"))
        self.session.apply(AudioDelta("r1", b"\x00\x01"))
        self.playback.played_ms = 15
        self.session.apply(ResponseFinished("r1", FinishReason.FAILED, "connection lost"))
        self.assertFalse(self.session.apply(AudioDelta("r1", b"\x00\x02")))

        response = self.session.turns[0].response
        self.assertEqual(response.error, "connection lost")
        self.assertEqual(response.finish_reason, FinishReason.FAILED)
        self.assertEqual(response.answer.text, "先检查播放队列。")
        self.assertFalse(response.answer.finished)
        self.assertEqual(response.played_ms, 15)
        self.assertEqual(self.playback.queued, [])


class StreamingSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_barge_in_keeps_accepting_input_while_backend_cancels(self) -> None:
        fake = FakeBackend()
        backend: BackendSession = fake
        playback = FakePlayback()
        session = SessionController(playback)
        events = backend.events()

        session.start_turn(1)
        await backend.commit_turn(1)
        for event in (
            ResponseStarted(1, "r1"),
            TextDelta("r1", TextChannel.ANSWER, "已经显示的正文。"),
            AudioDelta("r1", b"\x00\x01"),
        ):
            fake.outgoing.put_nowait(event)
            self.assertTrue(session.apply(await anext(events)))

        playback.played_ms = 90
        request = session.start_turn(2)
        self.assertEqual(request, Interruption("r1", 90, True))
        self.assertEqual(playback.queued, [])
        pending = asyncio.create_task(backend.interrupt(request))
        await fake.interrupt_received.wait()

        frame = AudioFrame(b"\x00\x02", sequence=42, captured_ns=1_000_000_000)
        await backend.push_audio(frame)
        self.assertEqual(fake.input_audio, [frame])
        self.assertFalse(pending.done())
        for event in (
            AudioDelta("r1", b"\x00\x03"),
            TextDelta("r1", TextChannel.ANSWER, "迟到的正文。"),
            TextDelta("r1", TextChannel.SPOKEN, "迟到的口播转写。"),
            ResponseFinished("r1", FinishReason.CANCELLED),
        ):
            fake.outgoing.put_nowait(event)
            self.assertFalse(session.apply(await anext(events)))

        fake.release_interrupt.set()
        self.assertEqual(await pending, InterruptionResult(True, True))
        await backend.commit_turn(2)
        self.assertEqual(fake.committed_turns, [1, 2])
        for event in (ResponseStarted(2, "r2"), AudioDelta("r2", b"\x00\x04")):
            fake.outgoing.put_nowait(event)
            self.assertTrue(session.apply(await anext(events)))

        previous = session.turns[0].response
        self.assertTrue(previous.interrupted)
        self.assertEqual(previous.answer.text, "已经显示的正文。")
        self.assertEqual(previous.spoken.text, "")
        self.assertEqual(playback.queued, [AudioDelta("r2", b"\x00\x04")])
        await backend.close()
        with self.assertRaises(StopAsyncIteration):
            await anext(events)


if __name__ == "__main__":
    unittest.main()
