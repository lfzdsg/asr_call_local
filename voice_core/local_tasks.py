"""Recognize a narrow, read-only local Windows disk-space query."""
import ctypes
from ctypes import wintypes
import os
import re
import shutil
import sys


_SPACE = re.compile(
    r"(?:(?:你)?(?:可不可以|能不能|可以|能))?"
    r"(?:请|帮我|麻烦你)?(?:看一下|看看|看下|查询|查一下|查查|告诉我|看|查)?"
    r"(?:我的|我这台|我)?(?:这台电脑|电脑|系统|本机)?(?:上|里)?的?"
    r"(?:(?P<drive>[A-Za-z])[:：]?盘)?"
    r"(?:(?:磁盘|硬盘|存储|储存|盘符)(?:空间|容量|还剩多少|还有多少|剩多少|剩余多少)?"
    r"|(?:剩余|可用|空闲)空间|(?:还有|还剩|剩|有)多少(?:(?:磁盘|硬盘|存储|储存)?(?:空间|容量))?)"
    r"(?:还有多少|还剩多少|剩余多少|是多少|有多少|怎么样)?(?:吗|呢)?",
    re.I,
)


def disk_request(text: str) -> re.Match | None:
    clean = re.sub(r"^\s*(?:后台任务|/agent)[\s，,：:。]*", "", text.strip(), flags=re.I)
    clean = re.sub(r"^\s*(?:我的意思是|意思是|我只是想|我是想|我是说|我想知道)[\s，,：:。]*", "", clean)
    clean = re.sub(r"[\s，,。！？!?；;]+", "", clean)
    # A question must name storage explicitly or name a drive.
    match = _SPACE.fullmatch(clean)
    if match and (match["drive"] or any(word in clean for word in ("磁盘", "硬盘", "存储", "储存", "空间"))):
        return match
    return None


def fixed_drives():
    if sys.platform != "win32":
        return []
    get_type = ctypes.windll.kernel32.GetDriveTypeW
    get_type.argtypes = (wintypes.LPCWSTR,)
    get_type.restype = wintypes.UINT
    return [path for path in os.listdrives() if get_type(path) == 3]


def describe_disk_space(drive: str | None) -> tuple[str, str]:
    readings = []
    for path in fixed_drives():
        if drive and path[:1].casefold() != drive.casefold():
            continue
        try:
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        readings.append((path.rstrip("\\/"), usage.free / 2**30, usage.total / 2**30))
    if not readings:
        message = "没有读到指定磁盘的剩余空间。" if drive else "没有读到本机磁盘的剩余空间。"
        return message, message
    written = "\n".join(f"{label} 剩余 {free:.1f} GiB / 共 {total:.1f} GiB"
                        for label, free, total in readings)
    spoken = "，".join(f"{label[0]} 盘还剩 {free:.1f} G" for label, free, _ in readings[:3]) + "。"
    if len(readings) > 3:
        spoken += "其他盘的空间在屏幕上。"
    return written, spoken
