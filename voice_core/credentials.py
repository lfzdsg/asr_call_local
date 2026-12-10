"""Store an API key as a generic, machine-local Windows credential."""
import ctypes as ct
from ctypes import wintypes as wt
import sys


class _Credential(ct.Structure):
    _fields_ = [
        ("Flags", wt.DWORD), ("Type", wt.DWORD), ("TargetName", wt.LPWSTR),
        ("Comment", wt.LPWSTR), ("LastWritten", wt.FILETIME),
        ("CredentialBlobSize", wt.DWORD), ("CredentialBlob", ct.POINTER(ct.c_ubyte)),
        ("Persist", wt.DWORD), ("AttributeCount", wt.DWORD), ("Attributes", ct.c_void_p),
        ("TargetAlias", wt.LPWSTR), ("UserName", wt.LPWSTR),
    ]


_GENERIC = 1
_LOCAL_MACHINE = 2
_NOT_FOUND = 1168
_PCredential = ct.POINTER(_Credential)


def _api(name, args, result=wt.BOOL):
    if sys.platform != "win32":
        raise OSError("API 密钥保存只支持 Windows 凭据管理器。")
    fn = getattr(ct.WinDLL("advapi32.dll", use_last_error=True), name)
    fn.argtypes = args
    fn.restype = result
    return fn


def _error():
    return ct.WinError(ct.get_last_error())


def read_key(target: str) -> str | None:
    read = _api("CredReadW", [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.POINTER(_PCredential)])
    free = _api("CredFree", [ct.c_void_p], None)
    ptr = _PCredential()
    if not read(target, _GENERIC, 0, ct.byref(ptr)):
        if ct.get_last_error() == _NOT_FOUND:
            return None
        raise _error()
    try:
        cred = ptr.contents
        return ct.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-8")
    finally:
        free(ptr)


def write_key(target: str, key: str) -> None:
    raw = key.encode("utf-8")
    if not raw or len(raw) > 2560 or "\0" in key:
        raise ValueError("API Key 不能为空、不能含 NUL，且不能超过 2560 字节。")
    buf = (ct.c_ubyte * len(raw)).from_buffer_copy(raw)
    cred = _Credential(Type=_GENERIC, TargetName=target, CredentialBlobSize=len(raw),
                       CredentialBlob=buf, Persist=_LOCAL_MACHINE, UserName="asr_local")
    write = _api("CredWriteW", [_PCredential, wt.DWORD])
    try:
        if not write(ct.byref(cred), 0):
            raise _error()
    finally:
        ct.memset(buf, 0, len(raw))


def delete_key(target: str) -> None:
    delete = _api("CredDeleteW", [wt.LPCWSTR, wt.DWORD, wt.DWORD])
    if not delete(target, _GENERIC, 0) and ct.get_last_error() != _NOT_FOUND:
        raise _error()
