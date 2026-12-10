import asyncio
import io
import unittest
from contextlib import aclosing, redirect_stdout
from threading import Event

from voice_core.audio import PlaybackBuffer
from voice_core.cascade import CascadeSession, Message, ReplyText
from voice_core.chat import recent_history, run_conversation
from voice_core.protocol import (
    AudioDelta, AudioFormat, AudioFrame, FinishReason, InputTranscript, ResponseFinished, TextChannel, TextDelta,
)
from voice_core.session import Response, TextOutput, Turn
from voice_core.turns import SpeechTurns


class ReplyTextTests(unittest.TestCase):
    def test_split_delimiters_never_reach_spoken_or_written_outputs(self) -> None:
        parser = ReplyText()
        parts = [parser.push(piece) for piece in ("  <sp", "eech>先做个备份。", "</sp", "eech>\n1. ", "导出数据库")]
        self.assertEqual("".join(spoken for spoken, _ in parts), "先做个备份。")
        self.assertEqual("".join(answer for _, answer in parts) + parser.finish(), "\n1. 导出数据库")

    def test_plain_or_unclosed_output_does_not_go_to_tts(self) -> None:
        for text in ("```python\nprint(1)\n```", "<speech>没有闭合的口播和正文"):
            parser = ReplyText()
            spoken, answer = parser.push(text)
            self.assertEqual(spoken, "")
            self.assertTrue((answer + parser.finish()).strip())

        parser = ReplyText()
        self.assertEqual(parser.push("<speech>运行 `command`。</speech>执行步骤"), ("", "执行步骤"))


class TurnDetectionTests(unittest.TestCase):
    def test_preroll_onset_and_trailing_silence(self) -> None:
        turns = SpeechTurns(pre_roll=4, onset=2, silence=3)
        decisions = [False, True, False, True, True, False, True, False, False, False]
        results = [turns.accept(AudioFrame(b"", n, n * 20_000_000), speech) for n, speech in enumerate(decisions)]
        self.assertTrue(all(result is None for result in results[:4]))
        self.assertTrue(results[4].started)
        self.assertEqual([frame.sequence for frame in results[4].frames], [1, 2, 3, 4])
        self.assertFalse(any(result.ended for result in results[4:-1]))
        self.assertTrue(results[-1].ended)

    def test_history_keeps_visible_text_when_a_reply_is_interrupted(self) -> None:
        complete = Response("r1", answer=TextOutput(["完整回答。"], finished=True), finish_reason=FinishReason.COMPLETED)
        cut = Response("r2", answer=TextOutput(["未完成回答"]), finish_reason=FinishReason.CANCELLED, interrupted=True)
        turns = (Turn(1, InputTranscript(1, "第一个问题", True), complete),
                 Turn(2, InputTranscript(2, "第二个问题", True), cut))
        self.assertEqual(recent_history(turns), (
            Message("user", "第一个问题"), Message("assistant", "完整回答。"),
            Message("user", "第二个问题"), Message("assistant", "未完成回答"),
        ))


class FakeRecognizer:
    def __init__(self) -> None:
        self.turn = 0
        self.blocks = 0

    def start(self) -> None:
        self.turn += 1
        self.blocks = 0

    def accept(self, pcm: bytes) -> str:
        self.blocks += 1
        return f"问题{self.turn}"

    def finish(self) -> str:
        return f"问题{self.turn}" if self.blocks else ""


class FakeSpeech:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> bytes:
        self.texts.append(text)
        return b"\x01\x00" * 400


class CascadeTests(unittest.IsolatedAsyncioTestCase):
    async def test_unstructured_answer_gets_a_second_request_for_spoken_wording(self) -> None:
        class Model:
            calls = 0

            async def stream(self, messages):
                self.calls += 1
                if self.calls == 1:
                    yield "### 备份数据库\n先导出数据库，再验证能否恢复。"
                else:
                    self.assert_preview_input = messages[-1].content
                    yield "先说结论，保留重要条件。先导出一份备份，再试着恢复一次。"

        audio_format = AudioFormat(1000)
        model = Model()
        speech = FakeSpeech()
        backend = CascadeSession(FakeRecognizer(), model, speech, audio_format, audio_format, rewrite_fallback=True)
        self.addAsyncCleanup(backend.close)
        backend.start_turn(1, ())
        await backend.push_audio(AudioFrame(b"\x01\x00", 0, 0))
        await backend.commit_turn(1)
        async with aclosing(backend.events()) as events, asyncio.timeout(5):
            received = []
            async for event in events:
                received.append(event)
                if isinstance(event, ResponseFinished):
                    break

        self.assertEqual(model.calls, 2)
        self.assertIn("先导出数据库，再验证能否恢复。", model.assert_preview_input)
        self.assertNotIn("问题1", model.assert_preview_input)
        self.assertEqual(speech.texts, ["先导出一份备份，再试着恢复一次。"])
        answer = [event.text for event in received if isinstance(event, TextDelta) and event.channel is TextChannel.ANSWER]
        self.assertEqual(answer, ["### 备份数据库\n先导出数据库，再验证能否恢复。"])

    async def test_echo_and_prompt_labels_never_reach_the_synthesizer(self) -> None:
        question = "请用三步讲讲怎么备份文件"
        written = "详细步骤：\n1. 先选好要备份的文件。\n2. 把文件复制到移动硬盘。\n3. 检查能否打开备份。"

        class Recognizer(FakeRecognizer):
            def finish(self):
                return question

        class Model:
            calls = 0

            async def stream(self, messages):
                self.calls += 1
                if self.calls == 1:
                    yield f"<speech>{question}。</speech>{written}"
                else:
                    yield f"问题：{question} 正文：{written}"

        audio_format = AudioFormat(1000)
        speech = FakeSpeech()
        backend = CascadeSession(Recognizer(), Model(), speech, audio_format, audio_format)
        self.addAsyncCleanup(backend.close)
        backend.start_turn(1, ())
        await backend.push_audio(AudioFrame(b"\x01\x00", 0, 0))
        await backend.commit_turn(1)
        async with aclosing(backend.events()) as events, asyncio.timeout(5):
            received = []
            async for event in events:
                received.append(event)
                if isinstance(event, ResponseFinished):
                    break

        self.assertEqual(speech.texts, ["先选好要备份的文件。"])
        self.assertEqual([event.text for event in received if isinstance(event, TextDelta)
                          and event.channel is TextChannel.ANSWER], [written])

    async def test_audio_starts_before_written_answer_is_available(self) -> None:
        release_answer = asyncio.Event()

        class Model:
            async def stream(self, messages):
                yield "<speech>先备份。</speech>"
                await release_answer.wait()
                yield "步骤一：导出数据库。"

        audio_format = AudioFormat(1000)
        speech = FakeSpeech()
        backend = CascadeSession(FakeRecognizer(), Model(), speech, audio_format, audio_format)
        self.addAsyncCleanup(backend.close)
        backend.start_turn(1, ())
        await backend.push_audio(AudioFrame(b"\x01\x00", 0, 0))
        await backend.commit_turn(1)
        observed = []
        async with aclosing(backend.events()) as events, asyncio.timeout(5):
            async for event in events:
                observed.append(event)
                if isinstance(event, AudioDelta):
                    release_answer.set()
                if isinstance(event, ResponseFinished):
                    break

        first_audio = next(i for i, event in enumerate(observed) if isinstance(event, AudioDelta))
        answer = next(i for i, event in enumerate(observed)
                      if isinstance(event, TextDelta) and event.channel is TextChannel.ANSWER)
        self.assertLess(first_audio, answer)
        self.assertEqual(speech.texts, ["先备份。"])
        self.assertEqual(observed[-1].reason, FinishReason.COMPLETED)

    async def test_live_controller_interrupts_reply_and_routes_next_turn(self) -> None:
        audio_rendered = asyncio.Event()
        first_stream_closed = asyncio.Event()

        class Model:
            def __init__(self) -> None:
                self.calls = []

            async def stream(self, messages):
                self.calls.append(tuple(messages))
                if len(self.calls) == 1:
                    try:
                        yield "<speech>旧口播。</speech>已经显示的正文。"
                        await asyncio.Event().wait()
                    finally:
                        first_stream_closed.set()
                else:
                    yield "<speech>新口播。</speech>新问题的完整回答。"

        async def source():
            sequence = 0
            for voiced in (True, True, *([False] * 30)):
                yield AudioFrame(bytes([voiced, 0]), sequence, 0)
                sequence += 1
            await audio_rendered.wait()
            for _ in range(2):
                yield AudioFrame(b"\x01\x00", sequence, 0)
                sequence += 1

        audio_format = AudioFormat(1000)
        playback = PlaybackBuffer(audio_format)
        text_model = Model()
        speech = FakeSpeech()
        backend = CascadeSession(FakeRecognizer(), text_model, speech, audio_format, audio_format)
        loop = asyncio.get_running_loop()

        async def render():
            out = memoryview(bytearray(20))
            while True:
                now = loop.time()
                if playback.render(out, now=now, play_at=now):
                    audio_rendered.set()
                await asyncio.sleep(0.01)

        worker = asyncio.create_task(render())
        try:
            with redirect_stdout(io.StringIO()):
                async with asyncio.timeout(8):
                    turns = await run_conversation(source(), lambda frame: frame.pcm[0] == 1, backend, playback, lambda: True)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

        first, second = turns
        self.assertTrue(first_stream_closed.is_set())
        self.assertTrue(first.response.interrupted)
        self.assertEqual(first.response.answer.text, "已经显示的正文。")
        self.assertEqual(second.response.answer.text, "新问题的完整回答。")
        self.assertEqual(second.response.spoken.text, "新口播。")
        self.assertEqual(speech.texts, ["旧口播。", "新口播。"])
        self.assertEqual(text_model.calls[1][-3:], (
            Message("user", "问题1"), Message("assistant", "已经显示的正文。"), Message("user", "问题2"),
        ))

    async def test_streaming_tts_cuts_device_and_discards_in_flight_pcm(self) -> None:
        heard_first = asyncio.Event()
        old_llm_closed = asyncio.Event()
        release_chunk = Event()
        old_tts_closed = Event()
        played = set()
        cuts = []

        class Recognizer(FakeRecognizer):
            def finish_job(self):
                text = self.finish()
                return lambda: text

        class Model:
            async def stream(self, messages):
                if messages[-1].content == "问题1":
                    try:
                        yield "<speech>旧口播。</speech>旧回复。"
                        await asyncio.Event().wait()
                    finally:
                        old_llm_closed.set()
                else:
                    yield "<speech>先保存。再关闭。</speech>这是新回复。"

        class Speech:
            def __init__(self):
                self.segments = []

            def stream_pcm(self, text):
                self.segments.append(text)
                if text == "旧口播。":
                    try:
                        yield b"\x11\x00" * 20
                        release_chunk.wait(2)
                        yield b"\x55\x00" * 20
                    finally:
                        old_tts_closed.set()
                else:
                    yield b"\x22\x00" * 20

        async def source():
            for index, voiced in enumerate((1, 1, *([0] * 30))):
                yield AudioFrame(bytes([voiced, 0]), index, 0)
            await heard_first.wait()
            yield AudioFrame(b"\x01\x00", 32, 0)
            yield AudioFrame(b"\x01\x00", 33, 0)

        def cut():
            cuts.append(True)
            release_chunk.set()

        audio_format = AudioFormat(1000)
        playback = PlaybackBuffer(audio_format)
        speech = Speech()
        backend = CascadeSession(Recognizer(), Model(), speech, audio_format, audio_format)
        loop = asyncio.get_running_loop()

        async def render():
            out = memoryview(bytearray(40))
            while True:
                now = loop.time()
                playback.render(out, now=now, play_at=now)
                played.update(out[::2])
                if 0x11 in played:
                    heard_first.set()
                await asyncio.sleep(0.01)

        worker = asyncio.create_task(render())
        try:
            with redirect_stdout(io.StringIO()):
                async with asyncio.timeout(8):
                    turns = await run_conversation(source(), lambda frame: frame.pcm[0] == 1,
                                                   backend, playback, lambda: True, cut_output=cut)
        finally:
            release_chunk.set()
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        self.assertEqual(cuts, [True])
        self.assertTrue(old_llm_closed.is_set())
        self.assertTrue(old_tts_closed.is_set())
        self.assertEqual(speech.segments, ["旧口播。", "先保存。", "再关闭。"])
        self.assertNotIn(0x55, played)
        self.assertIn(0x22, played)
        self.assertEqual(turns[1].response.answer.text, "这是新回复。")

class BackgroundAnnouncementTests(unittest.IsolatedAsyncioTestCase):
    async def test_announcement_uses_existing_tts_without_text_model(self):
        class Agent:
            notice = ("项目用 " + chr(96) + "start_voice_quick.cmd" + chr(96) + " 启动。", "结果在屏幕上。")

            def take_announcement(self):
                result, self.notice = self.notice, None
                return result

        fmt = AudioFormat(1000)
        speech = FakeSpeech()
        backend = CascadeSession(FakeRecognizer(), None, speech, fmt, fmt, agent=Agent())
        self.addAsyncCleanup(backend.close)
        self.assertTrue(backend.announce_background(1))
        self.assertFalse(backend.announce_background(2))
        async with aclosing(backend.events()) as events:
            received = []
            async with asyncio.timeout(2):
                async for event in events:
                    received.append(event)
                    if isinstance(event, ResponseFinished):
                        break
        self.assertTrue(any(isinstance(event, AudioDelta) for event in received))
        self.assertTrue(any("start_voice_quick.cmd" in text for text in speech.texts))
        await asyncio.sleep(0)
        self.assertFalse(backend.announce_background(2))
