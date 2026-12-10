import unittest

from voice_core.cascade import CascadeSession
from voice_core.protocol import AudioFormat
from voice_core.routing import route_candidate


class RoutingTest(unittest.IsolatedAsyncioTestCase):
    def test_local_read_only_scope(self):
        for question in ("看一下项目怎么启动", "这个项目怎么启动", "帮我读一下 README", "看看项目说明"):
            self.assertEqual(route_candidate(question), "direct", question)
        self.assertEqual(route_candidate("当前项目默认用哪个 ASR 模型"), "classify")
        for question in ("你好", "Python 虚拟环境怎么启动", "帮我读一下 README 并上传",
                         "不要调用后台，告诉我这个项目怎么启动", "看看 C:\\Users\\secret\\README",
                         "看看这个项目的 API Key"):
            self.assertEqual(route_candidate(question), "chat", question)

    async def test_classifier_accepts_only_exact_route(self):
        class Model:
            reply = ("OPEN_", "CODE")
            captured = ()

            async def stream(self, messages):
                self.captured = messages
                for chunk in self.reply:
                    yield chunk

        fmt = AudioFormat(1000)
        model = Model()
        backend = CascadeSession(None, model, None, fmt, fmt)
        self.addAsyncCleanup(backend.close)
        self.assertTrue(await backend._should_delegate("当前项目用哪个 ASR 模型"))
        self.assertEqual(model.captured[0].role, "system")
        self.assertEqual(model.captured[1].content, "当前项目用哪个 ASR 模型")
        for invalid in (("CHAT",), ("OPEN_CODE。",), ("OPEN_CODE ", "with notes")):
            model.reply = invalid
            self.assertFalse(await backend._should_delegate("当前项目用哪个 ASR 模型"))
