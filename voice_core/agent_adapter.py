"""Provider-independent interface between the voice app and an agent runtime."""
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class AgentRequest:
    conversation: str
    workspace: Path
    text: str
    allow_public_search: bool = False
    voice_prompt: str | None = None
    voice_context: str = ""
    voice_history: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class AgentEvent:
    kind: Literal["text", "tool", "usage"]
    text: str = ""
    name: str = ""
    state: str = ""
    usage: dict | None = None
    tool_id: str = ""


class AgentAdapter(Protocol):
    name: str
    def stream(self, request: AgentRequest) -> AsyncIterator[AgentEvent]: ...
    async def cancel(self, conversation: str) -> None: ...
    async def close(self) -> None: ...


def adapter_names():
    return ("opencode",)


def connect_adapter(name, client) -> AgentAdapter:
    if name == "opencode":
        from .opencode_adapter import OpenCodeAdapter
        return OpenCodeAdapter(client)
    raise ValueError(f"Unsupported agent adapter: {name}")
