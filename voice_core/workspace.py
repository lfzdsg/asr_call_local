"""Resolve user-supplied local Windows workspace links without opening file contents."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_HIDDEN = {".ssh", ".aws", ".gnupg", "appdata", "windows", "programdata", "$recycle.bin"}
_PREFIX = re.compile(r"^(?:(?:帮我|请)?(?:切换到|切到|打开|查看|看一下|读取)\s*(?:这个)?(?:目录|工作区)?\s*)",
                     re.I)


def candidate(text):
    clean = _PREFIX.sub("", text.strip()).strip().strip("*").strip().strip(chr(96)).strip().strip('"').strip("'")
    if clean.startswith("file:///"):
        try:
            parts = urlsplit(clean)
            if parts.netloc or parts.query or parts.fragment:
                return None
            clean = unquote(parts.path).lstrip("/")
        except ValueError:
            return None
    return clean if _DRIVE.match(clean) and "\n" not in clean and "\r" not in clean else None


def resolve_workspace(raw):
    if not _DRIVE.match(raw) or any(x in raw[2:] for x in (":", "*", "?", '"', "<", ">", "|")):
        raise ValueError("请贴一个本机项目目录的绝对路径。")
    try:
        path = Path(raw).resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("这个目录不存在或当前无法读取，请核对路径。") from None
    if (not path.is_dir() or not _DRIVE.match(str(path)) or path.parent == path
            or any(p.lower() in _HIDDEN for p in path.parts)
            or path == Path.home() or path in Path.home().parents):
        raise ValueError("请选择具体的项目文件夹，不能把整个磁盘或系统目录交给 OpenCode。")
    return path
