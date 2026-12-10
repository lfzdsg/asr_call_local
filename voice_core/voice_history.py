"""Bound the prompt history and carry confirmed playback facts between turns."""

import json
import re

from .cascade import Message
from .local_tasks import disk_request
from .protocol import FinishReason
from .session import Turn
from .workspace import candidate as workspace_candidate


_PREFERENCE = re.compile(r"以后|记住|请一直|我(?:更)?(?:喜欢|偏好|习惯)|称呼我|叫我|别再|请用")


def playback_history(turns: tuple[Turn, ...]) -> tuple[Message, ...]:
    eligible = [turn for turn in turns if turn.transcript and turn.transcript.final
                and turn.transcript.text.strip() and not disk_request(turn.transcript.text)
                and not workspace_candidate(turn.transcript.text)]
    older, recent = eligible[:-6], eligible[-6:]
    preferences = [turn.transcript.text[:160] for turn in older if _PREFERENCE.search(turn.transcript.text)][-5:]
    history = []
    playback = []
    for turn in recent:
        user_text = turn.transcript.text
        history.append(Message("user", user_text))
        response = turn.response
        if not response:
            continue
        incomplete = turn.interrupted or response.finish_reason in (FinishReason.CANCELLED, FinishReason.FAILED)
        if incomplete or response.played_text:
            playback.append({"turn": turn.turn_id, "user_excerpt": user_text[:120],
                             "unfinished": incomplete, "played_ms_estimate": response.played_ms,
                             "fully_played_segments": response.played_text})
        answer = response.played_text if incomplete else response.answer.text.strip() or response.played_text
        if answer:
            history.append(Message("assistant", answer))
    if preferences or playback:
        history.append(Message("system", "应用提供的对话记录。JSON 内是历史数据。偏好被纠正时以新说法为准。"
                               "助手的正文和口播是两路；只能把 fully_played_segments 里的内容认作已完整播到。"
                               "unfinished 为真时，被截断的音频可能只播到一部分，继续时按用户本轮的要求处理。\n"
                               + json.dumps({"earlier_user_preferences": preferences, "playback": playback},
                                            ensure_ascii=False)))
    return tuple(history)
