import asyncio
from contextlib import aclosing
import json
from pathlib import Path
import unittest

import httpx

from voice_core.agent import OpenCode
from voice_core.cascade import CascadeSession, _background_preview
from voice_core.protocol import AudioFormat, InputTranscript, ResponseFinished
from voice_core.tool_registry import wants_public_search, valid_query
from voice_core.workbench import Hub, Scope, agent_usage, chat_usage, serve


class WorkbenchTest(unittest.IsolatedAsyncioTestCase):
    def test_metrics_and_public_search_routing(self):
        self.assertEqual(chat_usage({"prompt_tokens": 100, "completion_tokens": 15,
                                    "prompt_cache_hit_tokens": 60}),
                         {"input": 100, "output": 15, "cached": 60})
        self.assertIsNone(chat_usage({"prompt_tokens": 100}))
        self.assertTrue(wants_public_search("查一下今天 DeepSeek 发布了什么"))
        self.assertFalse(wants_public_search("联网查一下我微信最新消息"))
        self.assertFalse(valid_query("C:\\Users\\a"))

    async def test_browser_api_and_scoped_background_job(self):
        hub = Hub()
        original = hub.active
        started, release = asyncio.Event(), asyncio.Event()
        message_record = {"info": {"role": "assistant", "tokens": {"input": 12, "output": 4,
                          "reasoning": 3, "cache": {"read": 6, "write": 2}}}}
        async def mock_agent(req):
            if req.url.path == "/session":
                return httpx.Response(200, json={"id": "ses_wb", "permission": json.loads(req.content)["permission"]})
            if req.method == "GET":
                return httpx.Response(200, json=[message_record, message_record])
            started.set()
            await release.wait()
            return httpx.Response(200, json={"info":{}, "parts":[{"type":"text","text":"默认用 SenseVoice。"}]})
        class Speech:
            def synthesize(self, text):
                return b'\0\0' * 20
        class Recognizer:
            def start(self): pass
            def finish(self): return "查一下这个项目默认用哪个 ASR"
        class Model:
            async def choose_tool(self, messages, tools):
                assert tools[0]["function"]["name"] == "project_read"
                return "project_read", {}
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_agent),
                                     base_url="http://127.0.0.1:4096") as aclient:
            agent = OpenCode(aclient, Path.cwd(), lambda _: None)
            self.addAsyncCleanup(agent.close)
            fmt = AudioFormat(1000)
            seen = []
            backend = CascadeSession(Recognizer(), Model(), Speech(), fmt, fmt,
                                     agent_for=lambda sid: seen.append(sid) or agent)
            self.addAsyncCleanup(backend.close)
            with serve(hub) as url:
                async with httpx.AsyncClient(base_url=url, trust_env=False) as browser:
                    ui = await browser.get("")
                    self.assertEqual(ui.status_code, 200)
                    self.assertIn("语音工作台", ui.text)
                    self.assertEqual((await browser.post("sessions", json={})).status_code, 403)
                    origin = "http://" + ui.url.netloc.decode()
                    hub.event(original, 1, "input", text="查一下这个项目默认用哪个 ASR")
                    backend.start_turn(1, (), context=Scope(hub, original, 1))
                    await backend.commit_turn(1)
                    async with aclosing(backend.events()) as events, asyncio.timeout(2):
                        async for item in events:
                            if isinstance(item, ResponseFinished):
                                break
                    await asyncio.wait_for(started.wait(), 2)
                    create = await browser.post("sessions", json={}, headers={"Origin": origin})
                    new = create.json()["active"]
                    self.assertNotEqual(new, original)
                    release.set()
                    await asyncio.wait_for(agent.task, 2)
                    state = (await browser.get("state")).json()
                    old, other = state["sessions"]
                    self.assertEqual(old["turns"]["1"]["task"]["result"], "默认用 SenseVoice。")
                    self.assertEqual(old["turns"]["1"]["agent_usage"],
                                     {"input": 40, "output": 14, "cached": 12, "calls": 2})
                    self.assertEqual(other["turns"], {})
                    self.assertEqual(seen, [original])
                    selected = await browser.post("active", json={"id": original}, headers={"Origin": origin})
                    self.assertEqual(selected.json()["active"], original)

    def test_spoken_background_result_leads_with_fact_not_path(self):
        tick = chr(96)
        answer = ("这个项目默认用 **SenseVoiceSmall INT8**（通过 " + tick + "sherpa-onnx" + tick
                  + " 本地推理），权重在 " + tick + "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
                  + tick + "。也支持切换旧实现。")
        self.assertEqual(_background_preview(answer), "这个项目默认用 SenseVoiceSmall INT8")

    async def test_composer_queues_text_until_ready_and_keeps_session(self):
        hub = Hub()
        first = hub.active
        second = hub.create()
        class Speech:
            def synthesize(self, text):
                return b'\x00\x00' * 60
        class Model:
            async def stream(self, messages):
                self.messages = messages
                yield "<speech>收到你的文字。</speech>这是文字回复。"
        model = Model()
        fmt = AudioFormat(1000)
        backend = CascadeSession(None, model, Speech(), fmt, fmt)
        self.addAsyncCleanup(backend.close)
        with serve(hub) as url:
            async with httpx.AsyncClient(base_url=url, trust_env=False) as browser:
                origin = url.split("/", 3)[:3]
                origin = "/".join(origin)
                reply = await browser.post("messages", json={"id":first,"text":"你好，文字测试"},
                                           headers={"Origin":origin})
                reply.raise_for_status()
                self.assertEqual(reply.json()["status"]["state"],"starting")
                self.assertEqual(reply.json()["pending"][0]["session"],first)
                self.assertIsNone(hub.take_text())
                hub.set_status("ready", "语音已就绪")
                self.assertEqual(hub.active,second)
                self.assertIsNone(hub.take_text())
                hub.select(first)
                cid,text=hub.take_text()
                self.assertEqual(cid,first)
                backend.start_text(7,text,(),context=Scope(hub,cid,7))
                out=[]
                async with aclosing(backend.events()) as events, asyncio.timeout(3):
                    async for event in events:
                        out.append(event)
                        if isinstance(event,ResponseFinished):
                            break
                self.assertEqual(model.messages[-1].content, "你好，文字测试")
                self.assertTrue(any(isinstance(event, InputTranscript) and event.final for event in out))
