"""Opt-in bridge to a loopback OpenCode V1 server."""
import asyncio
import re
from pathlib import Path
from collections.abc import Callable
from contextlib import suppress
from time import monotonic

import httpx

from .tool_registry import WEB_SEARCH_INSTRUCTIONS, permits_public_search
from .workbench import agent_usage, event, scope


_START = re.compile(
    r"^(?:后台任务|/agent|(?:交给|让|用)?\s*open\s*code)(?:\s*[:：,，]\s*|\s+|(?=[\u4e00-\u9fff]))(.+)$", re.I)
_SEARCH_RULE = {"permission": "voice_web_search", "pattern": "*", "action": "allow"}
_RULES = [{"permission": "*", "pattern": "*", "action": "deny"}]
_RULES += [{"permission": name, "pattern": "*", "action": "allow"}
           for name in ("read", "glob", "grep", "list")]
_RULES += [{"permission": "read", "pattern": pattern, "action": "deny"}
           for pattern in ("*.env", "*.env.*", "*.pem", "*.key")]


class OpenCode:
    def __init__(self, client: httpx.AsyncClient, workspace: Path, notify: Callable[[str], None]) -> None:
        self.client = client
        self.params = {"directory": str(workspace.resolve(strict=True))}
        self.notify = notify
        self.task: asyncio.Task | None = None
        self.result: str | None = None
        self.summary = "还没有后台任务。"
        self._waiting_until = 0.0
        self._announcement: tuple[str, str] | None = None

    def set_workspace(self, selected: Path) -> None:
        if self.task and not self.task.done():
            raise ValueError("当前还有后台任务，等它结束后再切换目录。")
        self.params = {"directory": str(selected)}
        self.clear_pending()

    def take_announcement(self) -> tuple[str, str] | None:
        result, self._announcement = self._announcement, None
        return result

    def clear_pending(self) -> None:
        self._waiting_until = 0.0

    def submit(self, text: str, *, routed: bool = False) -> tuple[str, str] | None:
        """An explicit wake word optionally stages one more voice turn."""
        match = _START.fullmatch(text.strip())
        cmd = text.strip().rstrip("。！？!?.，,:：；;").strip().lower()
        waiting = monotonic() < self._waiting_until
        if cmd in ("后台任务", "/agent"):
            if self.task and not self.task.done():
                msg = "已经有一个后台任务在运行。"
            else:
                self._waiting_until = monotonic() + 20
                msg = "请说要做什么。"
            return msg, msg
        self.clear_pending()
        if cmd == "取消后台任务" or (waiting and cmd in ("取消", "算了", "不用了", "先不做")):
            if self.task and not self.task.done():
                if not self.task.cancelling():
                    self.task.cancel()
                msg = "正在请求取消后台任务。"
            elif waiting:
                msg = "好，不提交后台任务。"
            else:
                msg = "没有正在运行的后台任务。"
            return msg, msg
        if cmd in ("查看后台结果", "后台结果", "后台进度"):
            if cmd != "后台进度":
                self._announcement = None
            return self.result or self.summary, self.summary
        if not (match or waiting or routed):
            return None
        if self.task and not self.task.done():
            msg = "已经有一个后台任务在运行。"
        else:
            self.result = None
            self.summary = "后台任务正在运行。"
            event("tool", name="project_read")
            event("task", state="queued", label="OpenCode · 项目查询")
            self.task = asyncio.create_task(self.run(match[1].strip() if match else text.strip()))
            msg = "我去查一下项目文件，有结果会告诉你。" if routed else "已提交后台任务。你可以继续和我说话。"
        return msg, msg

    async def post(self, path: str, body: dict | None = None, *, timeout=10):
        try:
            response = await self.client.post(path, params=self.params, json=body, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"OpenCode HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"OpenCode 连接失败或超时（{type(exc).__name__}）") from exc

    async def run(self, question: str) -> None:
        session = None
        completed = False
        try:
            search_allowed = permits_public_search(question)
            rules = [*_RULES, _SEARCH_RULE] if search_allowed else _RULES
            created = await self.post("/session", {"title": "asr_local read-only voice task", "permission": rules})
            ident = created.get("id", "")
            if not isinstance(ident, str) or not re.fullmatch(r"ses_[A-Za-z0-9_-]+", ident):
                raise RuntimeError("OpenCode 未返回有效会话 ID。")
            session = "/session/" + ident
            if created.get("permission") != rules:
                raise RuntimeError("OpenCode 未确认只读权限；没有提交任务。")
            event("task", state="running", detail="只读会话已建立，等待 OpenCode 处理。")
            payload = {"parts": [{"type": "text", "text": question}]}
            if search_allowed:
                payload["system"] = WEB_SEARCH_INSTRUCTIONS
            reply = await self.post(session + "/message", payload,
                                    timeout=httpx.Timeout(10, read=120))
            if reply.get("info", {}).get("error"):
                raise RuntimeError("OpenCode 模型返回错误，请查看 OpenCode 会话。")
            answer = "\n".join(str(p.get("text", "")) for p in reply.get("parts", [])
                               if p.get("type") == "text").strip()
            if not answer:
                raise RuntimeError("OpenCode 未返回正文。")
            self.result = "".join(c for c in answer if c.isprintable() or c in "\n\t")
            self.summary = "后台任务完成，详细结果在屏幕上。"
            self._announcement = self.result, self.summary
            completed = True
            self.notify(f"{self.summary}\n{self.result}")
            event("task", state="completed", detail="OpenCode 已返回结果。", result=self.result[:22000])
            if scope.get() is not None:
                try:
                    records = await self.client.get(session + "/message", params=self.params, timeout=3)
                    records.raise_for_status()
                    event("agent_usage", data=agent_usage(records.json()))
                except Exception:
                    pass
        except asyncio.CancelledError:
            if not completed:
                self.summary = "后台任务已取消等待。"
                event("task", state="cancelled", detail=self.summary)
            raise
        except Exception as exc:
            self.summary = "后台任务没有完成，详情在屏幕上。"
            self.result = str(exc)
            self._announcement = "", self.summary
            event("task", state="failed", detail=self.summary, result=self.result[:500])
            self.notify(f"{self.summary}\n{self.result}")
        finally:
            if session and not completed:
                try:
                    stopped = await self.post(session + "/abort", timeout=3)
                    if stopped is not True:
                        raise RuntimeError("OpenCode 未确认停止。")
                except Exception:
                    self.notify("未确认 OpenCode 已停止，请检查它的会话。")

    async def close(self) -> None:
        if self.task is not None and not self.task.done():
            if not self.task.cancelling():
                self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
