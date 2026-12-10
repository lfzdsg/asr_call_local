"""Conversation state owned by one event-loop task."""

from dataclasses import dataclass, field
from typing import Protocol

from .protocol import (
    AudioDelta,
    AudioFinished,
    BackendEvent,
    FinishReason,
    InputTranscript,
    Interruption,
    ResponseFinished,
    ResponseStarted,
    SpokenSegmentFinished,
    TextChannel,
    TextDelta,
    TextFinished,
)


class Playback(Protocol):
    """In-memory commands from the controller to the playback owner."""

    def start(self, response_id: str) -> None: ...

    def enqueue(self, chunk: AudioDelta) -> None:
        """Raise BufferError without consuming the chunk if the buffer is full."""
        ...

    def finish(self, response_id: str) -> None:
        """Mark the end of input. Report actual playback completion separately."""
        ...

    def stop(self, response_id: str) -> int:
        """Invalidate queued audio for this response and return estimated played ms."""
        ...


@dataclass(slots=True)
class TextOutput:
    _chunks: list[str] = field(default_factory=list)
    finished: bool = False

    @property
    def text(self) -> str:
        return "".join(self._chunks)


@dataclass(slots=True)
class Response:
    response_id: str
    answer: TextOutput = field(default_factory=TextOutput)
    spoken: TextOutput = field(default_factory=TextOutput)
    audio_finished: bool = False
    playback_pending: bool = False
    played_ms: int = 0
    finish_reason: FinishReason | None = None
    interrupted: bool = False
    error: str | None = None
    spoken_segments: list[SpokenSegmentFinished] = field(default_factory=list)
    playback_drained: bool = False

    @property
    def played_text(self) -> str:
        return " ".join(segment.text for segment in self.spoken_segments
                        if self.playback_drained or segment.end_ms <= self.played_ms)


@dataclass(slots=True)
class Turn:
    turn_id: int
    transcript: InputTranscript | None = None
    response: Response | None = None
    interrupted: bool = False


class SessionController:
    """Apply audio and model events serially on the owning task.

    Turn IDs increase across the session. The application or adapter calls
    start_turn before events for that turn. Dispatch returned interruption
    requests to the backend asynchronously, after local playback has stopped.
    Treat returned turn and response records as read-only views.
    """

    def __init__(self, playback: Playback) -> None:
        self._playback = playback
        self._turns: dict[int, Turn] = {}
        self._current: Turn | None = None
        self._response_ids: set[str] = set()

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(self._turns.values())

    def start_turn(self, turn_id: int) -> Interruption | None:
        """Register a new user turn and stop any outstanding previous reply."""
        if self._current is not None and turn_id <= self._current.turn_id:
            return None

        interruption = self.interrupt_current()
        self._current = Turn(turn_id)
        self._turns[turn_id] = self._current
        return interruption

    def interrupt_current(self) -> Interruption | None:
        """Invalidate unfinished output immediately, including late start events."""
        turn = self._current
        if turn is None or turn.interrupted:
            return None

        response = turn.response
        if response is None:
            turn.interrupted = True
            return None

        generating = response.finish_reason is None
        if not generating and not response.playback_pending:
            return None

        turn.interrupted = True
        response.interrupted = True
        if generating:
            response.finish_reason = FinishReason.CANCELLED
        self._stop_playback(response)
        return Interruption(response.response_id, response.played_ms, generating)

    def apply(self, event: BackendEvent) -> bool:
        """Apply a backend event. Return false when its target is no longer writable."""
        if isinstance(event, InputTranscript):
            return self._apply_transcript(event)
        if isinstance(event, ResponseStarted):
            return self._start_response(event)

        response = self._active_response(event.response_id)
        if response is None or response.finish_reason is not None:
            return False

        if isinstance(event, (TextDelta, TextFinished)):
            track = response.answer if event.channel is TextChannel.ANSWER else response.spoken
            if track.finished:
                return False
            if isinstance(event, TextDelta):
                track._chunks.append(event.text)
            else:
                track.finished = True
        elif isinstance(event, AudioDelta):
            if response.audio_finished or not event.pcm:
                return False
            if not response.playback_pending:
                self._playback.start(event.response_id)
                response.playback_pending = True
            self._playback.enqueue(event)
        elif isinstance(event, AudioFinished):
            if response.audio_finished:
                return False
            self._finish_audio(response)
        elif isinstance(event, SpokenSegmentFinished):
            response.spoken_segments.append(event)
        elif isinstance(event, ResponseFinished):
            response.finish_reason = event.reason
            response.error = event.error
            if event.reason is FinishReason.COMPLETED:
                self._finish_audio(response)
            else:
                response.interrupted = event.reason is FinishReason.CANCELLED
                self._stop_playback(response)
        return True

    def playback_finished(self, response_id: str, played_ms: int) -> bool:
        """Acknowledge a drained audio stream from the playback task."""
        response = self._active_response(response_id)
        if response is None or not response.audio_finished or not response.playback_pending:
            return False

        response.playback_pending = False
        response.played_ms = played_ms
        response.playback_drained = True
        return True

    def _apply_transcript(self, event: InputTranscript) -> bool:
        turn = self._turns.get(event.turn_id)
        if turn is None or (turn.transcript is not None and turn.transcript.final):
            return False

        turn.transcript = event
        return True

    def _start_response(self, event: ResponseStarted) -> bool:
        turn = self._current
        if turn is None or turn.turn_id != event.turn_id or turn.interrupted:
            return False
        if turn.response is not None or event.response_id in self._response_ids:
            return False

        turn.response = Response(event.response_id)
        self._response_ids.add(event.response_id)
        return True

    def _active_response(self, response_id: str) -> Response | None:
        if self._current is None or self._current.interrupted:
            return None
        response = self._current.response
        if response is None or response.response_id != response_id:
            return None
        return response

    def _finish_audio(self, response: Response) -> None:
        if response.audio_finished:
            return
        response.audio_finished = True
        if response.playback_pending:
            self._playback.finish(response.response_id)

    def _stop_playback(self, response: Response) -> None:
        if response.playback_pending:
            response.played_ms = self._playback.stop(response.response_id)
            response.playback_pending = False
