"""Turn boundaries from frame-level speech decisions."""

from collections import deque
from dataclasses import dataclass

from .protocol import AudioFrame


@dataclass(frozen=True, slots=True)
class TurnAudio:
    frames: tuple[AudioFrame, ...]
    started: bool = False
    ended: bool = False


class SpeechTurns:
    def __init__(self, *, pre_roll: int = 10, onset: int = 2, silence: int = 30) -> None:
        if not 1 <= onset <= pre_roll or silence < 1:
            raise ValueError("Turn settings require 1 <= onset <= pre-roll and positive silence.")
        self._recent: deque[AudioFrame] = deque(maxlen=pre_roll)
        self._onset = onset
        self._gate_onset = onset
        self._silence = silence
        self._count = 0
        self.active = False

    def accept(self, frame: AudioFrame, speech: bool, *, onset: int | None = None) -> TurnAudio | None:
        if self.active:
            self._count = 0 if speech else self._count + 1
            ended = self._count >= self._silence
            if ended:
                self.active = False
                self._count = 0
            return TurnAudio((frame,), ended=ended)

        required = self._onset if onset is None else onset
        if not 1 <= required <= self._recent.maxlen:
            raise ValueError("Onset must fit the pre-roll buffer.")
        if required != self._gate_onset:
            self._gate_onset = required
            self._count = 0
        self._recent.append(frame)
        self._count = self._count + 1 if speech else 0
        if self._count < required:
            return None

        self.active = True
        self._count = 0
        frames = tuple(self._recent)
        self._recent.clear()
        return TurnAudio(frames, started=True)
