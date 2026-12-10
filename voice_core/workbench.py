"""Local-only, in-memory workbench and per-turn event context."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_urlsafe
from threading import RLock, Thread
from time import time
from urllib.parse import urlsplit
from uuid import uuid4
import json
import webbrowser


@dataclass(frozen=True)
class Scope:
    hub: "Hub"
    session: str
    turn: int


scope: ContextVar[Scope | None] = ContextVar("voice_scope", default=None)
runtime_hub: ContextVar["Hub | None"] = ContextVar("runtime_hub", default=None)


def event(kind, **fields):
    current = scope.get()
    if current is not None:
        current.hub.event(current.session, current.turn, kind, **fields)


def _count(v):
    return v if type(v) is int and v >= 0 else None


def chat_usage(data):
    if not isinstance(data, dict):
        return None
    input_count, output = _count(data.get("prompt_tokens")), _count(data.get("completion_tokens"))
    if input_count is None or output is None:
        return None
    hit = _count(data.get("prompt_cache_hit_tokens"))
    if hit is None:
        hit = _count((data.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if hit is not None and hit > input_count:
        hit = None
    return {"input": input_count, "output": output, "cached": hit}


def agent_usage(messages):
    """One OpenCode message per model step, with cache input separate from uncached."""
    input_count = output = calls = 0
    cached = 0
    for item in messages if isinstance(messages, list) else ():
        info = item.get("info", {}) if isinstance(item, dict) else {}
        if info.get("role") != "assistant":
            continue
        t = info.get("tokens") or {}
        plain, final = _count(t.get("input")), _count(t.get("output"))
        if plain is None or final is None:
            continue
        cache = t.get("cache") or {}
        hit = _count(cache.get("read"))
        input_count += plain + (hit or 0) + (_count(cache.get("write")) or 0)
        output += final + (_count(t.get("reasoning")) or 0)
        calls += 1
        cached = None if hit is None or cached is None else cached + hit
    return {"input": input_count, "output": output, "cached": cached, "calls": calls} if calls else None


class Hub:
    def __init__(self):
        self.lock = RLock()
        self.sessions = {}
        self.status = {'state': 'starting', 'text': '正在初始化语音服务…'}
        self.pending = deque()
        self.default_workspace = None
        self._active = self.create()

    @property
    def active(self):
        with self.lock:
            return self._active

    def create(self):
        with self.lock:
            if len(self.sessions) >= 24:
                raise ValueError("本次最多打开 24 个会话。")
            sid = uuid4().hex
            self.sessions[sid] = {"id": sid, "title": "新会话", "turns": {}, "created": time(), "workspace": self.default_workspace}
            self._active = sid
            return sid

    def select(self, sid):
        with self.lock:
            if not isinstance(sid, str) or sid not in self.sessions:
                raise ValueError("找不到这个会话。")
            self._active = sid

    def set_default_workspace(self, path):
        with self.lock:
            self.default_workspace = path
            for session in self.sessions.values():
                if session["workspace"] is None:
                    session["workspace"] = path

    def set_status(self, state, text):
        with self.lock:
            self.status = {"state": state, "text": text}

    def enqueue(self, sid, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2400:
            raise ValueError("请输入 1–2400 个字符。")
        clean = text.strip()
        with self.lock:
            if not isinstance(sid, str) or sid not in self.sessions:
                raise ValueError("找不到这个会话。")
            if self.status["state"] == "failed":
                raise ValueError("语音服务未启动，请看页面提示。")
            if len(self.pending) >= 12:
                raise ValueError("待发送的文字太多，请等当前任务完成。")
            self.pending.append({"session": sid, "id": uuid4().hex, "text": clean})

    def take_text(self):
        with self.lock:
            if self.status['state'] != 'ready':
                return None
            for i, item in enumerate(self.pending):
                if item["session"] == self._active:
                    del self.pending[i]
                    return item["session"], item["text"]
            return None

    def event(self, sid, tid, kind, **p):
        with self.lock:
            session = self.sessions[sid]
            turn = session["turns"].setdefault(tid, {
                "id": tid, "input": "", "answer": "", "spoken": "", "task": None, "tool": None,
                "chat_usage": [], "agent_usage": None, "state": "listening", "time": time(),
            })
            if kind == "input":
                turn["input"], turn["state"] = p["text"], "working"
                if session["title"] == "新会话":
                    session["title"] = p["text"][:42] or "新会话"
            elif kind in ("answer", "spoken"):
                turn[kind] = (turn[kind] + p["text"])[:16000]
            elif kind == "task":
                prior = turn["task"] or {}
                turn["task"] = {**prior, **p}
            elif kind == "tool":
                turn["tool"] = p["name"]
            elif kind == "workspace":
                session["workspace"] = p["path"]
            elif kind == "usage":
                turn["chat_usage"].append(p["data"])
            elif kind == "agent_usage":
                turn["agent_usage"] = p["data"]
            elif kind == "end":
                turn["state"] = p["state"]
            elif kind == "error":
                turn["error"] = p["text"][:300]

    def snapshot(self):
        with self.lock:
            return json.dumps({"active": self._active, "sessions": list(self.sessions.values()),
                               "status": self.status, "pending": list(self.pending)},
                              ensure_ascii=False).encode("utf-8")


@contextmanager
def serve(hub):
    key = token_urlsafe(24)
    prefix = "/" + key
    static = Path(__file__).with_name("workbench_ui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, *args):
            pass

        def respond(self, status, payload, content="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path).path
            if self.headers.get("Host") != self.server.host:
                self.respond(403, b"{}")
            elif path == prefix + "/":
                self.respond(200, static, "text/html; charset=utf-8")
            elif path == prefix + "/state":
                self.respond(200, hub.snapshot())
            else:
                self.respond(404, b"{}")

        def do_POST(self):
            path = urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 20000:
                    raise ValueError("请求过大")
                body = self.rfile.read(length)
                if (self.headers.get("Host") != self.server.host
                        or self.headers.get("Origin") != "http://" + self.server.host
                        or self.headers.get("Content-Type") != "application/json"):
                    self.respond(403, b"{}")
                    return
                if path not in (prefix + "/sessions", prefix + "/active", prefix + "/messages"):
                    self.respond(404, b"{}")
                    return
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("请求格式无效")
                if path.endswith("/sessions"):
                    hub.create()
                elif path.endswith("/messages"):
                    hub.enqueue(payload.get("id"), payload.get("text"))
                else:
                    hub.select(payload.get("id"))
            except (ValueError, UnicodeError) as exc:
                self.respond(400, json.dumps({"error": str(exc)}).encode())
                return
            self.respond(200, hub.snapshot())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://{server.host}{prefix}/"
    finally:
        server.shutdown()
        server.server_close()
        worker.join()

@contextmanager
def open_dashboard():
    hub = Hub()
    with serve(hub) as url:
        token = runtime_hub.set(hub)
        try:
            print(f"本机语音工作台：{url}", flush=True)
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            yield hub
        finally:
            runtime_hub.reset(token)
