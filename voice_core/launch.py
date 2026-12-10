"""Start the voice client with a cloud endpoint or explicit legacy local LLM."""

import argparse
import logging
import os
import socket
import subprocess
import sys
from datetime import datetime
from getpass import getpass
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
from urllib.parse import urlsplit

from . import chat
from .local_models import is_deepseek_url


def _wait_for_server(process: subprocess.Popen, base_url: str, log_path: Path) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = monotonic() + 45
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"本地模型服务提前退出（{process.returncode}）。日志：{log_path}")
        try:
            with opener.open(f"{base_url}/health", timeout=0.5) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        sleep(0.2)
    raise RuntimeError(f"等待本地模型服务超时。日志：{log_path}")


def _setting(value: str | None, prompt: str, variable: str, *, secret: bool = False) -> str:
    if not value:
        if not sys.stdin.isatty():
            raise ValueError(f"请在启动前设置 {variable}。")
        value = getpass(prompt) if secret else input(prompt)
    if not value.strip():
        raise ValueError(f"{variable} 不能为空。")
    return value.strip()


def _cloud_args(settings: argparse.Namespace) -> list[str]:
    preset = "https://api.deepseek.com" if settings.deepseek else os.environ.get("VOICE_LLM_BASE_URL")
    url = _setting(settings.llm_url or preset,
                   "Chat Completions API 地址（例如 https://api.openai.com/v1）：", "VOICE_LLM_BASE_URL")
    parsed = urlsplit(url)
    if (parsed.scheme not in ("https", "http") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("请输入有效的 HTTP(S) API 地址。密钥需单独填写。")
    deepseek = is_deepseek_url(url)
    preset_model = "deepseek-flash" if settings.deepseek and deepseek else os.environ.get("VOICE_LLM_MODEL")
    model = _setting(settings.model or preset_model or ("deepseek-flash" if deepseek else None),
                     "服务商提供的模型 ID：", "VOICE_LLM_MODEL")
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        key = os.environ.get("DEEPSEEK_API_KEY") if deepseek else None
        if not settings.deepseek:
            key = os.environ.get("VOICE_LLM_API_KEY") or key
        os.environ["VOICE_LLM_API_KEY"] = _setting(
            key, "API 密钥（输入不会显示）：",
            "DEEPSEEK_API_KEY" if settings.deepseek and deepseek else "VOICE_LLM_API_KEY", secret=True,
        )
    return ["--llm-url", url, "--model", model]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    launcher = argparse.ArgumentParser(add_help=False)
    launcher.add_argument("--gguf", type=Path)
    launcher.add_argument("--local-llm", action="store_true")
    launcher.add_argument("--deepseek", action="store_true")
    launcher.add_argument("--llm-url")
    launcher.add_argument("--model")
    settings, args = launcher.parse_known_args(args)
    if any(arg in ("--help", "-h") for arg in args):
        print("默认使用云端 Chat Completions。使用 --local-llm 或 --gguf PATH 启动本地文字模型。", flush=True)
        print("使用 --deepseek 直接选择 DeepSeek Flash。", flush=True)
        return chat.main(args)

    root = Path(__file__).resolve().parent.parent
    models = root / "models"
    server = models / "llama-cpu" / "llama-server.exe"
    gguf = models / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    if settings.gguf is not None:
        gguf = settings.gguf.resolve()
    elif not gguf.is_file():
        gguf = models / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    server_log = logs / f"llama-{name}.log"
    session_log = logs / f"voice-{name}.log"
    logging.basicConfig(filename=session_log, encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(message)s")

    try:
        if any(arg == "--agent-adapter" or arg.startswith("--agent-adapter=") for arg in args):
            print(f"正在启动 Agent 直连语音会话。日志：{session_log}", flush=True)
            return chat.main(["--vad-mode", "3", "--diagnostics", *args])
        if not settings.local_llm and settings.gguf is None:
            cloud = _cloud_args(settings)
            print(f"正在启动语音会话。联调日志：{session_log}", flush=True)
            return chat.main([*cloud, "--vad-mode", "3", "--diagnostics", *args])
        if not server.is_file() or not gguf.is_file():
            raise FileNotFoundError(f"缺少本地文字模型或服务程序：{gguf}，{server}")
        with socket.socket() as socket_candidate:
            socket_candidate.bind(("127.0.0.1", 0))
            port = str(socket_candidate.getsockname()[1])
        base_url = f"http://127.0.0.1:{port}"
        command = [str(server), "-m", str(gguf), "--alias", "local", "--host", "127.0.0.1",
                   "--port", port, "-ngl", "0", "-c", "4096", "-np", "1", "-t", "4"]
        print(f"正在启动本地文字模型。联调日志：{session_log}", flush=True)
        with server_log.open("wb") as log:
            with subprocess.Popen(command, cwd=server.parent, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW) as process:
                try:
                    _wait_for_server(process, base_url, server_log)
                    logging.info("Local text server ready (PID %s, port %s, model %s)",
                                 process.pid, port, gguf.name)
                    print("本地文字模型已就绪，正在打开音频设备。", flush=True)
                    return chat.main([
                        "--llm-url", f"{base_url}/v1",
                        "--model", "local", "--vad-mode", "3", "--diagnostics", *args,
                    ])
                finally:
                    if process.poll() is None:
                        process.terminate()
    except (EOFError, OSError, RuntimeError, ValueError) as exc:
        logging.error("Launch stopped: %s", exc)
        print(f"启动失败：{exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        logging.info("Launcher exited")


if __name__ == "__main__":
    raise SystemExit(main())
