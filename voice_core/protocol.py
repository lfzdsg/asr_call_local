"""Contracts shared by the session controller and model adapters."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class TurnDetection(Enum):
    APPLICATION = "application"
    BACKEND = "backend"


class TextChannel(Enum):
    ANSWER = "answer"
    SPOKEN = "spoken"


class FinishReason(Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class InterruptSupport(Enum):
    LOCAL_PLAYBACK_ONLY = "local_playback_only"
    CANCEL_GENERATION = "cancel_generation"
    TRUNCATE_CONTEXT = "truncate_context"


@dataclass(frozen=True, slots=True)
class AudioFormat:
    """Interleaved signed 16-bit little-endian PCM."""

    sample_rate: int
    channels: int = 1

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.channels <= 0:
            raise ValueError("Sample rate and channel count must be positive.")

    @property
    def bytes_per_frame(self) -> int:
        return 2 * self.channels


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    turn_detection: TurnDetection
    input_format: AudioFormat
    output_format: AudioFormat
    separate_answer_text: bool
    interrupt_support: InterruptSupport


@dataclass(frozen=True, slots=True)
class AudioFrame:
    pcm: bytes
    sequence: int
    captured_ns: int


@dataclass(frozen=True, slots=True)
class InputTranscript:
    """The current full ASR hypothesis. A final hypothesis supersedes partials."""

    turn_id: int
    text: str
    final: bool = False


@dataclass(frozen=True, slots=True)
class ResponseStarted:
    turn_id: int
    response_id: str


@dataclass(frozen=True, slots=True)
class TextDelta:
    """Append text to either the full answer or the spoken wording."""

    response_id: str
    channel: TextChannel
    text: str


@dataclass(frozen=True, slots=True)
class TextFinished:
    response_id: str
    channel: TextChannel


@dataclass(frozen=True, slots=True)
class AudioDelta:
    response_id: str
    pcm: bytes


@dataclass(frozen=True, slots=True)
class AudioFinished:
    response_id: str


@dataclass(frozen=True, slots=True)
class SpokenSegmentFinished:
    """A fully synthesized segment and its end position on the response audio timeline."""

    response_id: str
    text: str
    end_ms: int


@dataclass(frozen=True, slots=True)
class ResponseFinished:
    """Terminal event for the response as a whole, after all its output streams."""

    response_id: str
    reason: FinishReason
    error: str | None = None


BackendEvent = (
    InputTranscript | ResponseStarted | TextDelta | TextFinished | AudioDelta
    | AudioFinished | SpokenSegmentFinished | ResponseFinished
)


@dataclass(frozen=True, slots=True)
class Interruption:
    response_id: str
    played_ms: int
    cancel_generation: bool


@dataclass(frozen=True, slots=True)
class InterruptionResult:
    generation_cancelled: bool
    context_truncated: bool


class BackendSession(Protocol):
    """An open model session. Use one reader for its ordered output events."""

    @property
    def capabilities(self) -> BackendCapabilities: ...

    async def push_audio(self, frame: AudioFrame) -> None: ...

    async def commit_turn(self, turn_id: int) -> None:
        """Commit the input only in application-controlled turn mode."""
        ...

    def events(self) -> AsyncIterator[BackendEvent]: ...

    async def interrupt(self, request: Interruption) -> InterruptionResult: ...

    async def close(self) -> None: ...
