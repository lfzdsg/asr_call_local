import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from voice_core.agent_adapter import AgentEvent, AgentRequest
from voice_core.audio import PlaybackBuffer
from voice_core.cascade import CascadeSession
from voice_core.protocol import AudioDelta, AudioFinished, AudioFormat, FinishReason, ResponseFinished, SpokenSegmentFinished, TextDelta, TextChannel
from voice_core.quickstart import Settings, opencode_env, voice_args
from voice_core.opencode_adapter import OpenCodeAdapter, _VisibleParts
from voice_core.session import SessionController


class AgentAdapterTest(IsolatedAsyncioTestCase):
    def test_direct_does_not_forward_chat_api_options(self):
        self.assertIn("--agent-adapter",voice_args(Settings(agent=True),4201))
        self.assertNotIn("--deepseek",voice_args(Settings(agent=True),4201))
        self.assertIn("--agent",voice_args(Settings(agent=True,agent_mode="delegated"),4201))

    async def test_voice_starts_before_agent_finishes(self):
        release=asyncio.Event()
        seen=[]
        class Dummy:
            name="Test agent"
            async def stream(self,req):
                seen.append(req)
                yield AgentEvent("text",text="<spe")
                yield AgentEvent("text",text="ech>先打开设置。接着关掉自动更新。</spe")
                yield AgentEvent("text",text="ech>")
                await release.wait()
                yield AgentEvent("text",text="**详细操作**\n打开设置，找到自动更新并关闭。")
                yield AgentEvent("usage",usage={"input":10,"output":8,"cached":0})
        class Speech:
            def synthesize(self,txt): return b"\0\0"*20
        fmt=AudioFormat(1000)
        backend=CascadeSession(None,None,Speech(),fmt,fmt,adapter=Dummy())
        self.addAsyncCleanup(backend.close)
        backend.start_text(1,"普通聊聊",())
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            audio_seen=False
            body=""
            spoken=""
            async for e in events:
                if isinstance(e,TextDelta) and e.channel is TextChannel.ANSWER:
                    body+=e.text
                if isinstance(e,TextDelta) and e.channel is TextChannel.SPOKEN:
                    spoken+=e.text
                if isinstance(e,AudioDelta):
                    audio_seen=True
                    self.assertEqual(body, "")
                    release.set()
                if isinstance(e,ResponseFinished):
                    break
        self.assertTrue(audio_seen)
        self.assertEqual(spoken, "先打开设置。接着关掉自动更新。")
        self.assertEqual(body, "**详细操作**\n打开设置，找到自动更新并关闭。")
        self.assertEqual([(r.conversation, r.workspace, r.text) for r in seen], [("console", Path.cwd(), "普通聊聊")])
        self.assertTrue(seen[0].allow_public_search)

    async def test_slow_reply_speaks_one_progress_line_without_finishing_playback(self):
        for tool, progress in (("voice_web_search", "还在查资料，稍等一下。"), (None, "还在处理，稍等一下。")):
            with self.subTest(tool=tool):
                release = asyncio.Event()

                class Agent:
                    name = "Test agent"

                    async def stream(self, request):
                        if tool:
                            yield AgentEvent("tool", name=tool, state="running")
                        await release.wait()
                        if tool:
                            yield AgentEvent("tool", name=tool, state="completed")
                            yield AgentEvent("tool", name=tool, state="running")
                        yield AgentEvent("text", text="<speech>已经查到资料了。</speech>这是完整的结果。")

                class Speech:
                    def stream_pcm(self, text):
                        yield b"\x01\x00" * 20

                fmt = AudioFormat(1000)
                backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
                self.addAsyncCleanup(backend.close)
                controller = SessionController(PlaybackBuffer(fmt))
                controller.start_turn(1)
                events_seen = []
                with patch("voice_core.cascade._TOOL_PROGRESS_DELAY", 0.01), \
                        patch("voice_core.cascade._REPLY_PROGRESS_DELAY", 0.05):
                    backend.start_text(1, "帮我查资料。", ())
                    async with aclosing(backend.events()) as events, asyncio.timeout(3):
                        async for event in events:
                            self.assertTrue(controller.apply(event))
                            events_seen.append(event)
                            if isinstance(event, AudioDelta) and not release.is_set():
                                self.assertFalse(controller.turns[0].response.audio_finished)
                                release.set()
                            if isinstance(event, ResponseFinished):
                                self.assertIs(event.reason, FinishReason.COMPLETED)
                                break
                response = controller.turns[0].response
                self.assertEqual(response.spoken.text, progress + "已经查到资料了。")
                self.assertEqual(response.answer.text, "这是完整的结果。")
                self.assertEqual([e.end_ms for e in events_seen if isinstance(e, SpokenSegmentFinished)], [20, 40])
                self.assertEqual(sum(isinstance(e, AudioFinished) for e in events_seen), 1)

    async def test_interrupt_during_progress_stops_the_old_agent_and_speech(self):
        never = asyncio.Event()
        closed = asyncio.Event()
        synthesized = []

        class Agent:
            name = "Test agent"

            async def stream(self, request):
                if request.text == "帮我查资料。":
                    try:
                        yield AgentEvent("tool", name="voice_web_search", state="running")
                        await never.wait()
                    finally:
                        closed.set()
                yield AgentEvent("text", text="<speech>好，换个话题。</speech>你说吧。")

        class Speech:
            def stream_pcm(self, text):
                synthesized.append(text)
                yield b"\x01\x00" * 20

        fmt = AudioFormat(1000)
        playback = PlaybackBuffer(fmt)
        controller = SessionController(playback)
        backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
        self.addAsyncCleanup(backend.close)
        controller.start_turn(1)
        with patch("voice_core.cascade._TOOL_PROGRESS_DELAY", 0.01):
            backend.start_text(1, "帮我查资料。", ())
            async with aclosing(backend.events()) as events, asyncio.timeout(3):
                async for event in events:
                    controller.apply(event)
                    if isinstance(event, AudioDelta) and event.response_id == "cascade-1":
                        interruption = controller.start_turn(2)
                        self.assertEqual(interruption.response_id, "cascade-1")
                        self.assertEqual(playback.available_frames, 200)
                        await backend.interrupt(interruption)
                        await closed.wait()
                        backend.start_text(2, "先换个话题。", ())
                    if isinstance(event, ResponseFinished):
                        self.assertEqual(event.response_id, "cascade-2")
                        break
        self.assertEqual(synthesized, ["还在查资料，稍等一下。", "好，换个话题。"])
        self.assertEqual(controller.turns[1].response.answer.text, "你说吧。")

    async def test_direct_skips_plain_opening_and_uses_tagged_speech_after_a_tool(self):
        cases = (
            (
                (AgentEvent("text", text="当然可以。第一步是打开设置。"),),
                "第一步是打开设置。",
                "当然可以。第一步是打开设置。",
            ),
            (
                (
                    AgentEvent("text", text="我先查一下。\n"),
                    AgentEvent("tool", name="read", state="running"),
                    AgentEvent("tool", name="read", state="completed"),
                    AgentEvent("text", text="<speech>配置中已经关闭了自动更新。</speech>详细值为 `false`。"),
                ),
                "配置中已经关闭了自动更新。",
                "我先查一下。\n详细值为 `false`。",
            ),
            (
                (
                    AgentEvent("text", text="<speech>先看一下。</speech>"),
                    AgentEvent("tool", name="read", state="running"),
                    AgentEvent("tool", name="read", state="completed"),
                    AgentEvent("text", text="<sp"),
                    AgentEvent("text", text="eech>服务正在运行。</spe"),
                    AgentEvent("text", text="ech>状态为在线。"),
                ),
                "服务正在运行。",
                "状态为在线。",
            ),
            (
                (AgentEvent("text", text="<speech>稍等。先看一下。</speech><speech>服务正在运行。</speech>状态为在线。"),),
                "服务正在运行。",
                "状态为在线。",
            ),
            (
                (
                    AgentEvent("text", text="我准备检查服务的状态。\n"),
                    AgentEvent("tool", name="read", state="running"),
                    AgentEvent("text", text="服务正在运行。"),
                ),
                "服务正在运行。",
                "我准备检查服务的状态。\n服务正在运行。",
            ),
            (
                (
                    AgentEvent("text", text="<speech>服务正在运行。</speech>状态为在线。"),
                    AgentEvent("tool", name="read", state="completed"),
                ),
                "服务正在运行。",
                "状态为在线。",
            ),
            (
                (AgentEvent("text", text="<speech>先查看系统日志里的报错时间。</speech>打开系统日志定位报错时间。"),),
                "先查看系统日志里的报错时间。",
                "打开系统日志定位报错时间。",
            ),
        )
        for messages, expected_spoken, expected_body in cases:
            with self.subTest(messages=messages):
                class Adapter:
                    name = "Test agent"

                    async def stream(self, request):
                        for message in messages:
                            yield message

                synthesized = []

                class Speech:
                    def synthesize(self, text):
                        synthesized.append(text)
                        return b"\0\0" * 20

                fmt = AudioFormat(1000)
                backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Adapter())
                self.addAsyncCleanup(backend.close)
                backend.start_text(1, "第一步是什么？", ())
                body, spoken = [], []
                async with aclosing(backend.events()) as events, asyncio.timeout(3):
                    async for event in events:
                        if isinstance(event, TextDelta) and event.channel is TextChannel.ANSWER:
                            body.append(event.text)
                        if isinstance(event, TextDelta) and event.channel is TextChannel.SPOKEN:
                            spoken.append(event.text)
                        if isinstance(event, ResponseFinished):
                            break
                self.assertEqual("".join(body), expected_body)
                self.assertEqual(spoken, [expected_spoken])
                self.assertEqual(synthesized, [expected_spoken])

    async def test_search_preface_does_not_replace_result_and_caveat_from_written_answer(self):
        for with_tool in (True, False):
            with self.subTest(with_tool=with_tool):
                conclusion = "目前的公开评选更看好 ZywOo。"
                reason = "他已经获得一项年度个人奖。"
                caveat = "年度 TOP20 排名还没正式公布。"

                class Agent:
                    name = "Test agent"

                    async def stream(self, request):
                        yield AgentEvent("text", text="<speech>你是想问现在谁排第一吧？那我查一下最新排名。</speech>")
                        if with_tool:
                            yield AgentEvent("tool", name="voice_web_search", state="running")
                            yield AgentEvent("tool", name="voice_web_search", state="completed")
                        yield AgentEvent("text", text=f"\n你是说世界排名第一吗？{conclusion}{reason}\n"
                                        f"\n来源：\nhttps://example.test/ranking\n\n注：{caveat}")

                synthesized = []

                class Speech:
                    def stream_pcm(self, text):
                        synthesized.append(text)
                        yield bytes(40)

                fmt = AudioFormat(1000)
                backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
                self.addAsyncCleanup(backend.close)
                backend.start_text(1, "我的意思是，现实是top一。", ())
                events_seen = []
                async with aclosing(backend.events()) as events, asyncio.timeout(3):
                    async for event in events:
                        events_seen.append(event)
                        if isinstance(event, ResponseFinished):
                            self.assertIs(event.reason, FinishReason.COMPLETED)
                            break
                self.assertEqual(synthesized, [conclusion, reason, caveat])
                text = "".join(e.text for e in events_seen if isinstance(e, TextDelta) and e.channel is TextChannel.ANSWER)
                self.assertIn("https://example.test/ranking", text)
                self.assertEqual(sum(isinstance(e, AudioFinished) for e in events_seen), 1)

    async def test_final_tool_answer_still_plays_after_an_early_spoken_response(self):
        first_audio = asyncio.Event()
        synthesized = []

        class Agent:
            name = "Test agent"

            async def stream(self, request):
                yield AgentEvent("text", text="<speech>排名会根据评选变化。</speech>")
                await first_audio.wait()
                yield AgentEvent("tool", name="voice_web_search", state="running", tool_id="search-1")
                yield AgentEvent("tool", name="voice_web_search", state="completed", tool_id="search-1")
                yield AgentEvent("text", text="<speech>查到最新结果了。冠军是星河队。</speech>排名见正文。")

        class Speech:
            def stream_pcm(self, text):
                synthesized.append(text)
                yield bytes(40)

        fmt = AudioFormat(1000)
        backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
        self.addAsyncCleanup(backend.close)
        backend.start_text(1, "目前谁排名第一？", ())
        seals = 0
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            async for event in events:
                if isinstance(event, AudioDelta):
                    first_audio.set()
                if isinstance(event, AudioFinished):
                    seals += 1
                if isinstance(event, ResponseFinished):
                    self.assertIs(event.reason, FinishReason.COMPLETED)
                    break
        self.assertEqual(synthesized, ["排名会根据评选变化。", "查到最新结果了。", "冠军是星河队。"])
        self.assertEqual(seals, 1)

    def test_deltas_are_never_public_without_confirmed_text_type(self):
        f=_VisibleParts()
        self.assertEqual(f.delta("reason", "The user is asking about the VAD."),"")
        self.assertEqual(f.snapshot({"id":"reason","type":"reasoning","text":"hidden"}),"")
        self.assertEqual(f.delta("reason","More hidden work."),"")
        self.assertEqual(f.snapshot({"id":"reason","type":"text","text":"unexpected reclassification"}),"")
        self.assertEqual(f.delta("answer","用的是 WebRTC"),"")
        self.assertEqual(f.snapshot({"id":"answer","type":"text","text":""}),"用的是 WebRTC")
        self.assertEqual(f.delta("answer"," VAD。")," VAD。")
        self.assertEqual(f.snapshot({"id":"answer","type":"text","text":"用的是 WebRTC VAD。"}),"")
        self.assertEqual(f.snapshot({"id":"suppressed","type":"text","ignored":True,"text":"hidden"}),"")

    def test_deepseek_voice_model_disables_deep_thinking(self):
        cfg=json.loads(opencode_env(Settings(agent=True), "test-password")["OPENCODE_CONFIG_CONTENT"])
        model=cfg["provider"]["voice-deepseek"]["models"]["deepseek-flash"]
        self.assertEqual(model["options"]["thinking"], {"type": "disabled"})

    async def test_opencode_receives_playback_facts_but_replays_history_only_on_session_creation(self):
        prompts = []

        async def handler(request):
            if request.url.path == "/session":
                return httpx.Response(200, json={"id": "ses_voice", "permission": json.loads(request.content)["permission"]})
            if request.url.path == "/event":
                return httpx.Response(503)
            if request.url.path.endswith("/message"):
                prompts.append(json.loads(request.content))
                return httpx.Response(200, json={"info": {"id": "msg_r"}, "parts": []})
            raise AssertionError(request.url.path)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://localhost") as client:
            adapter = OpenCodeAdapter(client)
            request = AgentRequest("voice", Path.cwd(), "继续", voice_prompt="说口语。",
                                   voice_context="已完整播到第一句。", voice_history=(("user", "历史问题原文"),))
            for _ in range(2):
                _ = [event async for event in adapter.stream(request)]
        self.assertIn("历史问题原文", prompts[0]["system"])
        self.assertNotIn("历史问题原文", prompts[1]["system"])
        for prompt in prompts:
            self.assertIn("说口语。", prompt["system"])
            self.assertIn("已完整播到第一句。", prompt["system"])
            self.assertEqual(prompt["parts"], [{"type": "text", "text": "继续"}])

    async def test_direct_voice_search_authorization_respects_user_request(self):
        requests = []

        class Agent:
            name = "Test agent"

            async def stream(self, request):
                requests.append(request)
                yield AgentEvent("text", text="<speech>结果在屏幕上。</speech>这是测试结果。")

        class Speech:
            def synthesize(self, text):
                return bytes(40)

        fmt = AudioFormat(1000)
        backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
        self.addAsyncCleanup(backend.close)
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            for turn, question in enumerate(("帮我搜一下 Python 官方文档", "不要联网搜 Python 官方文档"), 1):
                backend.start_text(turn, question, ())
                async for event in events:
                    if isinstance(event, ResponseFinished):
                        break
        self.assertEqual([request.allow_public_search for request in requests], [True, False])

    async def test_direct_search_uses_weather_and_correction_context_and_reads_an_empty_reply(self):
        requests = []
        synthesized = []

        class Agent:
            name = "Test agent"

            async def stream(self, request):
                requests.append(request)
                if len(requests) == 5:
                    yield AgentEvent("tool", name="voice_web_search", state="blocked")
                else:
                    yield AgentEvent("text", text="<speech>我找到了资料。</speech>这是结果。")

        class Speech:
            def synthesize(self, text):
                synthesized.append(text)
                return bytes(40)

        fmt = AudioFormat(1000)
        backend = CascadeSession(None, None, Speech(), fmt, fmt, adapter=Agent())
        self.addAsyncCleanup(backend.close)
        questions = ("今天天气怎么样？", "成都", "帮我搜一下拍醒三零一二的官方文档。",
                     "我说的是Python三点一二。", "不要联网搜 Python 的文档。", "我说的是 Python 三点一三。")
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            for turn, question in enumerate(questions, 1):
                backend.start_text(turn, question, ())
                async for event in events:
                    if isinstance(event, ResponseFinished):
                        break
        self.assertEqual([request.allow_public_search for request in requests], [True, True, True, False, False])
        self.assertEqual(synthesized[0], "你想查哪个城市的天气？")
        self.assertIn("今天天气怎么样？", requests[0].voice_context)
        self.assertEqual(requests[0].text, "成都")
        self.assertEqual(synthesized[-1], "这轮没有联网，也没拿到可以播报的回答。")

    async def test_opencode_recovers_only_the_current_turn_answer_when_post_has_no_text(self):
        mid = None

        async def handler(request):
            nonlocal mid
            if request.url.path == "/session":
                return httpx.Response(200, json={"id": "ses_voice", "permission": json.loads(request.content)["permission"]})
            if request.url.path == "/event":
                return httpx.Response(503)
            if request.method == "POST":
                mid = json.loads(request.content)["messageID"]
                return httpx.Response(200, json={"info": {"id": "msg_tool"}, "parts": []})
            return httpx.Response(200, json=[
                {"info": {"id": "msg_final", "role": "assistant", "parentID": mid},
                 "parts": [{"id": "part_final", "type": "text", "text": "这轮查到结果了。"}]},
                {"info": {"id": "msg_previous", "role": "assistant", "parentID": "old"},
                 "parts": [{"id": "part_previous", "type": "text", "text": "上一轮的回复。"}]},
            ])

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://localhost") as client:
            adapter = OpenCodeAdapter(client)
            events = [event async for event in adapter.stream(AgentRequest("voice", Path.cwd(), "继续"))]
        self.assertEqual([event.text for event in events if event.kind == "text"], ["这轮查到结果了。"])
