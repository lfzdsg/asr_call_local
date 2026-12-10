import asyncio
import unittest
from contextlib import aclosing

from voice_core.cascade import CascadeSession
from voice_core.protocol import AudioFormat, FinishReason, InputTranscript, ResponseFinished, SpokenSegmentFinished
from voice_core.session import Response, TextOutput, Turn
from voice_core.voice_history import playback_history
from voice_core.voice_prompt import VOICE_SYSTEM_PROMPT


class VoiceHistoryTests(unittest.TestCase):
    def test_playback_prefix_and_preferences_exclude_unheard_and_partial_text(self):
        cut = Response("r-cut", answer=TextOutput(["屏幕上尚未念出的部分"]), played_ms=850,
                       finish_reason=FinishReason.CANCELLED, interrupted=True, spoken_segments=[
                           SpokenSegmentFinished("r-cut", "先记住起点。", 800),
                           SpokenSegmentFinished("r-cut", "还在播放这一句。", 1500),
                       ])
        turns = (
            Turn(1, InputTranscript(1, "以后用 Python 举例。", True)),
            *(Turn(n, InputTranscript(n, f"这是第 {n} 轮。", True)) for n in range(2, 8)),
            Turn(8, InputTranscript(8, "我想继续。", True), cut, True),
            Turn(9, InputTranscript(9, "尚在识别的中间结果")),
        )
        messages = playback_history(turns)
        self.assertEqual([m.content for m in messages if m.role == "assistant"], ["先记住起点。"])
        self.assertIn("以后用 Python 举例。", messages[-1].content)
        self.assertIn('"played_ms_estimate": 850', messages[-1].content)
        self.assertNotIn("尚未念出", str(messages))
        self.assertNotIn("还在播放", str(messages))
        self.assertNotIn("尚在识别", str(messages))


class VoiceDialogueTests(unittest.IsolatedAsyncioTestCase):
    async def test_conversational_fallback_uses_one_request_and_tracks_playable_segment(self):
        requests = []

        class Model:
            async def stream(self, messages):
                requests.append(messages)
                yield "当然可以。先试着打开设置。"

        class Speech:
            def stream_pcm(self, wording):
                self.wording = wording
                yield bytes(200)
                yield bytes(200)

        fmt = AudioFormat(1000)
        speech = Speech()
        backend = CascadeSession(None, Model(), speech, fmt, fmt, voice_prompt=True, voice_context=True)
        self.addAsyncCleanup(backend.close)
        backend.start_text(1, "第一步是什么？", ())
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            received = []
            async for event in events:
                received.append(event)
                if isinstance(event, ResponseFinished):
                    break
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0].content, VOICE_SYSTEM_PROMPT)
        self.assertEqual(speech.wording, "先试着打开设置。")
        marks = [e for e in received if isinstance(e, SpokenSegmentFinished)]
        self.assertEqual([(m.text, m.end_ms) for m in marks], [("先试着打开设置。", 200)])
