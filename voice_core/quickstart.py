"""Windows menu for local voice chat, with optional managed OpenCode V1."""
import argparse
import base64
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from shutil import which
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, ProxyHandler, build_opener
from urllib.parse import urlsplit

from . import credentials
from .agent_adapter import adapter_names
from .workbench import open_dashboard

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / ".voice-quick.json"
PRESETS = {"敏感": (80, 0), "平衡": (160, 4), "稳一点": (240, 6)}
VOICES = ("Vivian", "Serena", "Uncle_Fu", "Ryan", "Aiden", "Ono_Anna", "Sohee", "Eric", "Dylan")
ASR_LABELS = {
    "sensevoice": "SenseVoiceSmall INT8（CPU）",
    "nano": "Fun-ASR-Nano（GPU）",
    "qwen3": "Qwen3-ASR-0.6B INT8（CPU）",
    "qwen3-fp32": "Qwen3-ASR-0.6B FP32（CPU）",
    "zipformer": "Zipformer（CPU）",
}
MODEL = "deepseek-flash"
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _endpoint(value):
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
            or any(c.isspace() or c == "\\" for c in url)
            or not (parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in _LOOPBACK))):
        raise ValueError("自定义 API 请输入 HTTPS Base URL；本机地址可以用 HTTP，不要在 URL 中填密钥。")
    _ = parsed.port
    return url


def _target(endpoint):
    return "asr_local/api/" + sha256(endpoint.encode("utf-8")).hexdigest()



@dataclass(frozen=True)
class Settings:
    llm: str = "deepseek"
    agent: bool = False
    voice: str = "Vivian"
    barge: str = "平衡"
    mic_db: int = -40
    deepseek_model: str = MODEL
    api_url: str = ""
    api_model: str = ""
    agent_mode: str = "direct"
    agent_adapter: str = "opencode"
    asr: str = "sensevoice"

    def __post_init__(self):
        if not isinstance(self.asr, str) or self.asr not in ASR_LABELS:
            raise ValueError("无效的语音识别模型。")
        if self.agent_mode not in ("direct", "delegated") or self.agent_adapter not in adapter_names():
            raise ValueError("无效的 Agent 模式或适配器。")
        if self.llm not in ("deepseek", "custom", "local") or type(self.agent) is not bool:
            raise ValueError("无效的聊天模型或后台开关。")
        if self.voice not in VOICES or self.barge not in PRESETS:
            raise ValueError("无效的音色或打断档位。")
        if type(self.mic_db) is not int or not -90 <= self.mic_db <= 0:
            raise ValueError("麦克风门槛必须是 -90 到 0 的整数。")
        if not isinstance(self.deepseek_model, str) or not self.deepseek_model.strip():
            raise ValueError("DeepSeek 模型 ID 不能为空。")
        if not isinstance(self.api_url, str) or not isinstance(self.api_model, str):
            raise ValueError("API 地址和模型 ID 必须是文本。")
        if self.api_url:
            _endpoint(self.api_url)


def load_settings(path=None):
    path = SETTINGS if path is None else path
    try:
        return Settings(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Settings()


def save_settings(settings, path=None):
    path = SETTINGS if path is None else path
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(asdict(settings), handle, ensure_ascii=False, indent=2)
        except Exception:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def choose(label, options, current):
    for i, item in enumerate(options, 1):
        print(f"  {i}. {item}")
    while True:
        value = input(f"{label} [{current}]：").strip()
        if not value:
            return current
        if value.isascii() and value.isdecimal() and len(value) <= 2 and 1 <= int(value) <= len(options):
            return options[int(value) - 1]
        print("请输入序号，或按回车保留。")


def configure(settings):
    options = {"DeepSeek": "deepseek", "自定义 API（保存地址、模型和密钥）": "custom", "本地 GGUF": "local"}
    choices = {"关闭 Agent": (False, "direct"),
               "OpenCode 直连（推荐）": (True, "direct"),
               "旧模式：聊天模型 + OpenCode 后台": (True, "delegated")}
    current = next((k for k,v in choices.items() if v == (settings.agent, settings.agent_mode)), "关闭 Agent")
    enabled, mode = choices[choose("Agent 模式", tuple(choices), current)]
    llm = settings.llm
    if not enabled or mode == "delegated":
        current = next(k for k, v in options.items() if v == settings.llm)
        llm = options[choose("普通聊天模型", tuple(options), current)]
    barge = choose("播报时的打断灵敏度（敏感最快，稳一点更防误触）", tuple(PRESETS), settings.barge)
    voice = choose("音色", VOICES, settings.voice)
    while True:
        value = input(f"普通麦克风门槛 dBFS [{settings.mic_db}]：").strip()
        try:
            mic_db = settings.mic_db if not value else int(value)
        except ValueError:
            continue
        if -90 <= mic_db <= 0:
            break
    model = settings.deepseek_model
    if llm == "deepseek" or enabled:
        model = input(f"DeepSeek 模型 ID [{model}]：").strip() or model
    api_url, api_model = settings.api_url, settings.api_model
    if llm == "custom" and (not enabled or mode == "delegated"):
        api_url = api_url or os.environ.get("VOICE_LLM_BASE_URL", "")
        api_model = api_model or os.environ.get("VOICE_LLM_MODEL", "")
        api_url = _endpoint(input(f"API Base URL [{api_url or '例如 https://example.com/v1'}]：").strip() or api_url)
        api_model = input(f"API 模型 ID [{api_model or '必填'}]：").strip() or api_model
        if not api_model:
            raise ValueError("API 模型 ID 不能为空。")
    configured = replace(settings, llm=llm, agent=enabled, voice=voice, barge=barge, mic_db=mic_db,
                         deepseek_model=model, api_url=api_url, api_model=api_model, agent_mode=mode)
    configure_api(configured)
    return configured


def _api_entries(settings):
    if settings.llm == "deepseek" or settings.agent:
        yield "DeepSeek", "deepseek", "DEEPSEEK_API_KEY", True
    if settings.llm == "custom" and (not settings.agent or settings.agent_mode != "direct"):
        if not settings.api_url or not settings.api_model.strip():
            raise ValueError("请先选 2 配置，保存自定义 API 地址和模型 ID。")
        url = _endpoint(settings.api_url)
        yield url, url, "VOICE_LLM_API_KEY", urlsplit(url).hostname not in _LOOPBACK


def _inherited_key(scope, env_name):
    if scope != "deepseek":
        env_url = os.environ.get("VOICE_LLM_BASE_URL", "").strip().rstrip("/")
        if env_url != scope:
            return None
    return os.environ.get(env_name) or None


def configure_api(settings):
    for label, scope, env_name, required in _api_entries(settings):
        saved = credentials.read_key(_target(scope))
        inherited = _inherited_key(scope, env_name)
        hint = "回车保留已保存的密钥" if saved else (
            "回车继续使用环境变量" if inherited else ("必填" if required else "回车跳过，本地服务可不需要密钥"))
        key = getpass(f"{label} API Key（输入不显示，{hint}）：").strip()
        if key:
            credentials.write_key(_target(scope), key)
        elif required and not (saved or inherited):
            raise ValueError(f"{label} API Key 不能为空。")


def prepare_api(settings):
    for label, scope, env_name, required in _api_entries(settings):
        key = credentials.read_key(_target(scope)) or _inherited_key(scope, env_name)
        if not key and required:
            raise ValueError(f"{label} 还没设置 API Key。请在启动菜单选 2 保存一次。")
        if key:
            os.environ[env_name] = key
        else:
            os.environ.pop(env_name, None)


def voice_args(settings, port=None, *, asr=None):
    ms, boost = PRESETS[settings.barge]
    args = ["--asr", asr or settings.asr, "--tts-voice", settings.voice, "--mic-floor-db", str(settings.mic_db),
            "--barge-in-ms", str(ms), "--barge-in-boost-db", str(boost)]
    if settings.agent and settings.agent_mode == "direct" and port is not None:
        return args + ["--agent-adapter", settings.agent_adapter, "--opencode-port", str(port),
                       "--agent-workspace", str(ROOT)]
    if settings.llm == "deepseek":
        args += ["--deepseek", "--model", settings.deepseek_model]
    elif settings.llm == "local":
        args += ["--local-llm"]
    elif settings.llm == "custom" and settings.api_url and settings.api_model:
        args += ["--llm-url", _endpoint(settings.api_url), "--model", settings.api_model.strip()]
    if port is not None:
        args += ["--agent", "opencode", "--opencode-port", str(port), "--agent-workspace", str(ROOT)]
    return args


def opencode_env(settings, password):
    model = settings.deepseek_model
    config = {
        "model": f"voice-deepseek/{model}",
        "provider": {
            "voice-deepseek": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "DeepSeek",
                "options": {"baseURL": "https://api.deepseek.com/v1", "apiKey": "{env:DEEPSEEK_API_KEY}"},
                # DeepSeek's official endpoint otherwise enables thinking by default.
                "models": {model: {"name": model, "options": {"thinking": {"type": "disabled"}}}},
            },
        },
        "permission": {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "list": "allow",
                       "external_directory": "deny"},
        "mcp": {"voice_web": {"type": "local", "enabled": True,
                              "command": [sys.executable, "-I", "-B", "-X", "utf8",
                                          str(ROOT / "voice_core" / "mcp_web.py")]}},
        "share": "disabled",
    }
    env = dict(os.environ, OPENCODE_CONFIG_CONTENT=json.dumps(config, ensure_ascii=True),
               OPENCODE_SERVER_USERNAME="opencode", OPENCODE_SERVER_PASSWORD=password,
               OPENCODE_PURE="true", OPENCODE_DISABLE_PROJECT_CONFIG="true",
               OPENCODE_DISABLE_EXTERNAL_SKILLS="true")
    env.pop("VOICE_LLM_API_KEY", None)
    return env


@contextmanager
def managed_agent(settings):
    npx = which("npx.cmd")
    if npx is None:
        raise RuntimeError("找不到 npx.cmd，请确认 Node.js 已安装并在 PATH 里。")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise ValueError("请先选 2 配置，保存 OpenCode 使用的 DeepSeek API Key。")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    password = token_urlsafe(24)
    env = opencode_env(settings, password)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / f"opencode-quick-{port}.log"
    command = [npx, "--yes", "--package=opencode-ai@1", "--", "opencode", "serve",
               "--hostname", "127.0.0.1", "--port", str(port)]
    print(f"正在启动 OpenCode V1，首次需要通过 npm 下载。日志：{log}", flush=True)
    with log.open("wb") as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            opener = build_opener(ProxyHandler({}))
            token = base64.b64encode(f"opencode:{password}".encode()).decode()
            request = Request(f"http://127.0.0.1:{port}/global/health",
                              headers={"Authorization": f"Basic {token}"})
            until = monotonic() + 180
            while monotonic() < until:
                if child.poll() is not None:
                    raise RuntimeError(f"OpenCode 提前退出（{child.returncode}）。查看日志：{log}")
                try:
                    with opener.open(request, timeout=1) as response:
                        if json.load(response).get("healthy") is True:
                            break
                except (URLError, OSError, ValueError, AttributeError):
                    pass
                sleep(0.25)
            else:
                raise RuntimeError(f"等待 OpenCode 超时。查看日志：{log}")
            os.environ["OPENCODE_SERVER_USERNAME"] = "opencode"
            os.environ["OPENCODE_SERVER_PASSWORD"] = password
            yield port
        finally:
            if child.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW, check=False)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()


AGENT_RUNTIMES = {"opencode": managed_agent}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Show settings without starting devices or OpenCode.")
    mode.add_argument("--start", action="store_true", help="Start with saved settings without the menu.")
    mode.add_argument("--configure", action="store_true", help="Edit and save settings, then exit.")
    parser.add_argument("--asr", choices=ASR_LABELS, help="Override the saved ASR model for this launch.")
    parser.add_argument("--asr-hotword", action="append", default=[])
    parser.add_argument("--wav", type=Path, help="Replay a PCM16 recording instead of opening the microphone.")
    parser.add_argument("--voice-prompt", action="store_true", help="Use the conversational voice system prompt.")
    parser.add_argument("--voice-context", action="store_true", help="Use playback-aware conversation history.")
    parser.add_argument("--legacy-spoken-rewrite", action="store_true", help="Allow a second LLM request if speech formatting fails.")
    parser.add_argument("--workbench", action="store_true", help="Open the local voice workbench.")
    args = parser.parse_args(argv)
    open_workbench = args.workbench
    extra_args = []
    for term in args.asr_hotword:
        extra_args += ["--asr-hotword", term]
    if args.wav is not None:
        extra_args += ["--wav", str(args.wav)]
    for enabled, flag in ((args.voice_prompt, "--voice-prompt"), (args.voice_context, "--voice-context"),
                          (args.legacy_spoken_rewrite, "--legacy-spoken-rewrite")):
        if enabled:
            extra_args.append(flag)
    try:
        settings = load_settings()
        if args.dry_run:
            print(json.dumps(asdict(settings), ensure_ascii=False))
            print("语音参数（后台端口在启动时分配）:", subprocess.list2cmdline(
                voice_args(settings, "动态端口" if settings.agent else None, asr=args.asr) + extra_args
                + (["--workbench"] if open_workbench else [])))
            return 0
        if args.configure:
            save_settings(configure(settings))
            print("配置已保存；输入的 API Key 单独存放在 Windows 凭据管理器。")
            return 0
        if not args.start:
            while True:
                mode = ("OpenCode 直连" if settings.agent_mode == "direct" else "OpenCode 后台") if settings.agent else "关闭"
                print(f"\n识别：{ASR_LABELS[args.asr or settings.asr]} / 音色：{settings.voice} / 打断：{settings.barge} / Agent：{mode}")
                action = input("[回车/1] 启动  [2] 配置  [3] 仅语音启动  [4] 打开语音工作台  [5] 切换识别  [0] 退出：").strip()
                if action in ("", "1"):
                    break
                if action == "2":
                    settings = configure(settings)
                    save_settings(settings)
                    print("配置已保存；输入的 API Key 单独存放在 Windows 凭据管理器。")
                if action == "3":
                    settings = replace(settings, agent=False)
                    break
                if action == "4":
                    open_workbench = True
                    break
                if action == "5":
                    label = choose("本地语音识别", tuple(ASR_LABELS.values()), ASR_LABELS[settings.asr])
                    asr = next(name for name, title in ASR_LABELS.items() if title == label)
                    settings = replace(settings, asr=asr)
                    save_settings(settings)
                    print(f"识别模型已保存为 {label}。")
                if action == "0":
                    return 0
        with (open_dashboard() if open_workbench else nullcontext()) as hub:
            try:
                prepare_api(settings)
                if hub:
                    hub.set_status("starting", "正在启动 OpenCode…" if settings.agent else "正在初始化语音模型…")
                from . import launch

                with (AGENT_RUNTIMES[settings.agent_adapter](settings) if settings.agent else nullcontext()) as port:
                    if hub:
                        hub.set_status("starting", "后台已就绪，正在初始化语音…" if port else "正在初始化语音…")
                    code = launch.main(voice_args(settings, port, asr=args.asr) + extra_args
                                       + (["--workbench"] if open_workbench else []))
                if hub and code not in (0, 130):
                    hub.set_status("failed", "语音启动失败或已停止，详细错误在启动终端。")
                    if sys.stdin.isatty():
                        input("按回车关闭工作台。")
                return code
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                if hub:
                    hub.set_status("failed", "启动失败：" + str(exc)[:200])
                    if sys.stdin.isatty():
                        input("按回车关闭工作台。")
                raise
    except (OSError, ValueError, TypeError, RuntimeError, EOFError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
