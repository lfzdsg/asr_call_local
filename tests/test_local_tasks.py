import asyncio
from contextlib import aclosing
from pathlib import Path
import unittest
from unittest.mock import patch
import httpx

from voice_core.agent import OpenCode
from voice_core.cascade import CascadeSession
from voice_core.local_tasks import describe_disk_space, disk_request
from voice_core.protocol import AudioDelta, AudioFormat, ResponseFinished, TextChannel, TextDelta


class LocalTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_step_task_and_expiration(self):
        submitted = []

        async def record(ask):
            submitted.append(ask)

        async with httpx.AsyncClient() as client:
            agent = OpenCode(client, Path.cwd(), lambda _: None)
            agent.run = record
            self.assertIn("请说", agent.submit("后台任务。")[1])
            self.assertEqual(submitted, [])
            self.assertIn("已提交", agent.submit("告诉我该怎么启动")[1])
            await agent.task
            self.assertEqual(submitted, ["告诉我该怎么启动"])
            self.assertIsNone(agent.submit("继续闲聊"))
            agent.submit("后台任务，")
            self.assertIn("不提交", agent.submit("取消。")[1])
            self.assertIsNone(agent.submit("继续闲聊"))
            with patch("voice_core.agent.monotonic", return_value=10):
                agent.submit("后台任务")
            with patch("voice_core.agent.monotonic", return_value=31):
                self.assertIsNone(agent.submit("继续闲聊"))
            self.assertEqual(submitted, ["告诉我该怎么启动"])

    def test_disk_requests_and_local_result(self):
        for text in ("后台任务帮我看一下系统存储空间", "存储还有多少", "帮我看一下C盘还有多少空间",
                     "你可以看一下我电脑的存储空间还有多少吗？", "你能帮我看看这台电脑还剩多少存储空间吗？"):
            self.assertIsNotNone(disk_request(text), text)
        for text in ("后台任务", "讲讲磁盘怎么工作", "删除磁盘文件", "介绍一下存储架构",
                     "你可以看看我电脑还有多少内存吗？", "告诉我怎么查看磁盘空间"):
            self.assertIsNone(disk_request(text), text)
        self.assertEqual(disk_request("帮我看一下C盘还有多少空间")["drive"], "C")
        with patch("voice_core.local_tasks.fixed_drives", return_value=["C:\\", "D:\\"]), \
             patch("voice_core.local_tasks.shutil.disk_usage") as usage:
            usage.return_value.free = 7 * 2**30
            usage.return_value.total = 50 * 2**30
            answer, spoken = describe_disk_space("D")
            usage.assert_called_once_with("D:\\")
            self.assertIn("7.0 GiB", answer)
            self.assertIn("D 盘", spoken)

    async def test_conversational_disk_request_uses_local_data_and_outputs_audio(self):
        class Agent:
            name = "Unexpected agent"

            async def stream(self, request):
                raise AssertionError("Local disk queries must not invoke OpenCode")

        class Speech:
            def synthesize(self, text):
                return bytes(40)

        fmt = AudioFormat(1000)
        backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent(), voice_prompt=True, voice_context=True)
        self.addAsyncCleanup(backend.close)
        with patch("voice_core.local_tasks.fixed_drives", return_value=["C:\\"]), \
                patch("voice_core.local_tasks.shutil.disk_usage") as usage:
            usage.return_value.free = 7 * 2**30
            usage.return_value.total = 50 * 2**30
            backend.start_text(1, "你可以看一下我电脑的存储空间还有多少吗？", ())
            events = []
            async with aclosing(backend.events()) as stream, asyncio.timeout(3):
                async for event in stream:
                    events.append(event)
                    if isinstance(event, ResponseFinished):
                        break
        usage.assert_called_once_with("C:\\")
        self.assertTrue(any(isinstance(e, AudioDelta) for e in events))
        self.assertEqual([e.text for e in events if isinstance(e, TextDelta) and e.channel is TextChannel.SPOKEN],
                         ["C 盘还剩 7.0 G。"])
