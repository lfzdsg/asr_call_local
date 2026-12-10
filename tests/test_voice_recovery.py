import asyncio
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import httpx

from voice_core.agent_adapter import AgentRequest
from voice_core.audio import PlaybackBuffer
from voice_core.chat import run_conversation
from voice_core.opencode_adapter import OpenCodeAdapter
from voice_core.protocol import AudioFormat, AudioFrame, InputTranscript


class VoiceRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_turn_started_during_asr_replays_the_prefix(self):
        audio_format = AudioFormat(16000)
        class Backend:
            capabilities = SimpleNamespace(input_format=audio_format)
            def __init__(self):
                self.q = asyncio.Queue()
                self.commits = []
            def start_turn(self, turn, history, context=None):
                self.pcm = bytearray()
            async def push_audio(self, frame):
                self.pcm.extend(frame.pcm)
            async def commit_turn(self, turn):
                self.commits.append(bytes(self.pcm))
                if turn == 2:
                    await self.q.put(InputTranscript(1, "obsolete", final=True))
                    await self.q.put(InputTranscript(2, "", final=True))
            async def events(self):
                while True:
                    yield await self.q.get()
            def announce_background(self, turn, context=None):
                return False
            async def close(self):
                pass

        async def source():
            samples = [1, 1] + [0] * 35 + [2, 2] + [0] * 32
            for i, mark in enumerate(samples):
                yield AudioFrame(bytes([mark, 0]) * 320, i, i * 20_000_000)
                await asyncio.sleep(0)
        backend = Backend()
        with redirect_stdout(io.StringIO()):
            async with asyncio.timeout(5):
                turns = await run_conversation(source(), lambda f: f.pcm[0] != 0, backend,
                                               PlaybackBuffer(audio_format), lambda: True, merge_pending_ms=1000)
        first, merged = backend.commits
        self.assertTrue(merged.startswith(first))
        self.assertIn(b"\x02\x00", merged[len(first):])
        self.assertIsNone(turns[0].transcript)

    async def test_fast_asr_waits_for_turn_confirmation_before_agent(self):
        from voice_core.agent_adapter import AgentEvent
        from voice_core.cascade import CascadeSession
        from voice_core.protocol import ResponseFinished
        from contextlib import aclosing

        class Recognizer:
            def start(self):
                self.pcm = bytearray()
            def accept(self, block):
                self.pcm.extend(block)
                return ""
            def finish_job(self):
                pcm = bytes(self.pcm)
                return lambda: pcm.decode("ascii")
        class Speech:
            def synthesize(self, text):
                return b""
        class Agent:
            name = "offline"
            def __init__(self):
                self.seen = []
            async def stream(self, request):
                self.seen.append(request.text)
                yield AgentEvent("text", text="ok")
        fmt = AudioFormat(16000)
        agent = Agent()
        backend = CascadeSession(Recognizer(), None, Speech(), fmt, fmt, adapter=agent)
        self.addAsyncCleanup(backend.close)
        first, second = asyncio.Event(), asyncio.Event()
        backend.start_turn(1, ())
        await backend.push_audio(AudioFrame(b"AA", 0, 0))
        await backend.commit_turn(1, release=first)
        await asyncio.sleep(0.05)
        self.assertFalse(agent.seen)
        backend.start_turn(2, ())
        await backend.push_audio(AudioFrame(b"AA", 1, 0))
        await backend.push_audio(AudioFrame(b"BB", 2, 0))
        await backend.commit_turn(2, release=second)
        first.set()
        await asyncio.sleep(0.05)
        self.assertFalse(agent.seen)
        second.set()
        async with aclosing(backend.events()) as events, asyncio.timeout(3):
            async for event in events:
                if isinstance(event, ResponseFinished):
                    break
        self.assertEqual(agent.seen, ["AABB"])

    async def test_message_500_not_resent_and_next_input_gets_fresh_session(self):
        sessions, prompts = [], []

        async def handler(request):
            path = request.url.path
            if path == "/session":
                rules = json.loads(request.content)["permission"]
                sid = f"ses_{len(sessions) + 1}"
                sessions.append(sid)
                return httpx.Response(200, json={"id": sid, "permission": rules})
            if path == "/event":
                return httpx.Response(503)
            if path.endswith("/abort"):
                return httpx.Response(200, json=True)
            if path.endswith("/message"):
                prompts.append((path, json.loads(request.content)["parts"][0]["text"]))
                if path == "/session/ses_1/message":
                    return httpx.Response(500)
                return httpx.Response(200, json={"info": {"id": "msg_final"}, "parts": []})
            raise AssertionError(path)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://localhost") as client:
            adapter = OpenCodeAdapter(client)
            with self.assertRaisesRegex(RuntimeError, "OpenCode HTTP 500"):
                _ = [e async for e in adapter.stream(AgentRequest("voice", Path.cwd(), "first"))]
            self.assertEqual(prompts, [("/session/ses_1/message", "first")])
            _ = [e async for e in adapter.stream(AgentRequest("voice", Path.cwd(), "second"))]
            self.assertEqual(prompts[-1], ("/session/ses_2/message", "second"))
