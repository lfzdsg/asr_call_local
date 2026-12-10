import asyncio
import unittest
import json
from pathlib import Path
import httpx
from voice_core.agent import OpenCode

async def check():
    calls, notices = [], []
    started, release = asyncio.Event(), asyncio.Event()
    echo_permissions = True

    async def endpoint(req):
        calls.append(req.url.path)
        assert req.url.params["directory"].casefold() == str(Path.cwd()).casefold()
        if req.url.path == "/session":
            data = json.loads(req.content)
            return httpx.Response(200, json={"id": "ses_test", "permission": data["permission"] if echo_permissions else []})
        if req.url.path.endswith("/abort"):
            return httpx.Response(200, json=True)
        assert json.loads(req.content)["parts"][0]["text"] == "解释 README"
        started.set()
        await release.wait()
        return httpx.Response(200, json={"info": {}, "parts": [{"type": "text", "text": "README 说明了启动方式。"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint), base_url="http://127.0.0.1:4096") as c:
        agent = OpenCode(c, Path.cwd(), notices.append)
        assert agent.submit("普通聊天") is None
        assert "已提交" in agent.submit("后台任务，解释 README")[0]
        await started.wait()
        assert agent.task and not agent.task.done()
        assert "已" in agent.submit("后台任务，解释 README")[0]
        assert "正在运行" in agent.submit("后台进度。")[0]
        release.set()
        await agent.task
        assert agent.take_announcement()[0] == "README 说明了启动方式。"
        assert agent.take_announcement() is None
        assert agent.submit("后台结果。")[0] == "README 说明了启动方式。"
        assert "完成" in notices[-1]
        release.clear()
        started.clear()
        agent.submit("/agent 解释 README")
        await started.wait()
        assert "取消" in agent.submit("取消后台任务。")[0]
        await asyncio.gather(agent.task, return_exceptions=True)
        assert calls[-1].endswith("/abort")
        echo_permissions = False
        calls.clear()
        agent.submit("后台任务解释 README")
        await agent.task
        assert calls == ["/session", "/session/ses_test/abort"]
        assert "没有提交" in agent.result


class OpenCodeTest(unittest.IsolatedAsyncioTestCase):
    async def test_background_task_lifecycle_and_permissions(self):
        await check()
