"""Streaming ASR -> text generation -> short spoken reply."""

import asyncio
import logging
import re
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import date
from math import ceil
from time import monotonic
from typing import Protocol

from .audio import block_frames
from .agent_adapter import AgentRequest
from pathlib import Path
from .local_tasks import describe_disk_space, disk_request
from .routing import ROUTING_PROMPT, route_candidate
from .tool_registry import (
    TOOL_PROMPT, asks_for_weather_location, corrects_previous_input, declines_public_search, functions,
    is_weather_city_reply, needs_weather_city,
    permits_public_search, valid_query, wants_public_search,
)
from .voice_prompt import VOICE_SPEECH_LIMIT, VOICE_SYSTEM_PROMPT
from .workbench import event, scope
from .workspace import candidate as workspace_candidate, resolve_workspace
from .protocol import (
    AudioDelta, AudioFinished, AudioFormat, AudioFrame, BackendCapabilities, BackendEvent,
    FinishReason, InputTranscript, Interruption, InterruptionResult, InterruptSupport,
    ResponseFinished, ResponseStarted, SpokenSegmentFinished, TextChannel, TextDelta, TextFinished, TurnDetection,
)


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


class Recognizer(Protocol):
    def start(self) -> None: ...
    def accept(self, pcm: bytes) -> str: ...
    def finish(self) -> str: ...


class TextModel(Protocol):
    def stream(self, messages: Sequence[Message]) -> AsyncGenerator[str, None]: ...


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> bytes: ...


class StreamingSynthesizer(Protocol):
    def stream_pcm(self, text: str) -> Generator[bytes, None, None]: ...


_LOG = logging.getLogger(__name__)
_OPEN = "<speech>"
_CLOSE = "</speech>"
_SPEECH_TAG = re.compile(r"</?speech>")
_MAX_SPEECH = 160
_TOOL_PROGRESS_DELAY = 2.0
_REPLY_PROGRESS_DELAY = 4.0
_INSTRUCTIONS = Message("system", """Answer in the user's language. Use this exact output format:
<speech>One or two short, natural sentences to say aloud.</speech>
Then immediately write the full answer for the screen as ordinary Markdown.
In the spoken part, say the conclusion, next action and any essential caveat.
Use conversational language. Keep it under 120 characters if writing Chinese,
or 25 words in English. Keep commands, URLs, code, tables and long lists in the written answer.
Keep the facts and advice consistent between the two parts. Answer directly without restating the user's question.
For follow-up requests, use the previous written answer. Start with <speech>.""")
_SPOKEN_INSTRUCTIONS = Message("system", """Write a brief spoken preview of the supplied answer.
Use the user's language and the facts in the written answer. Say the conclusion and any essential condition
in one or two short conversational sentences. Return only the spoken wording as plain text.
Leave commands, code, URLs, tables and detailed lists on screen. Begin with the conclusion and omit headings.""")
_CHINESE_INSTRUCTIONS = Message("system", """请用中文回答。先输出 <speech>口语回答</speech>，
再另起一行写完整正文。口播只用一两句自然的短句，说清结论、下一步和重要条件。
直接回答，不复述问题或读出标题。用户要求展开某一步时，只解释前文对应的一步。
详细步骤、代码、链接和表格只放在正文里。口播和正文必须表达同一个结论。""")
_CHINESE_SPOKEN_INSTRUCTIONS = Message("system", """把给出的回答改写成一句或两句自然的中文口语。
先说结论，保留重要条件。即使原回答是英文，也请用中文转述。只输出口语句子，不加标题或标签。""")
_CHINESE_TEXT = re.compile(r"[\u3400-\u9fff]")
_SPEECH_LABEL = re.compile(
    r"(?:问题|提问|用户|正文|口播|回答|详细步骤|下一步|Question|Written answer|Spoken preview|Answer)\s*[:：]",
    flags=re.I,
)
_LIST_ITEM = r"(?:[-+*]\s+|\d{1,3}[.．、)](?!\d)\s*|[一二三四五六七八九十]+[、．]\s*)"
_SENTENCES = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+")
_SPOKEN_FILLER = re.compile(
    r"(?:当然可以|没问题|好的|收到|稍等(?:一下)?|等我一下|让我看看|"
    r"我?(?:先|来|这就)?(?:帮你)?(?:查|看|读|搜)(?:一下|一眼|看|查)|"
    r"of course|sure(?: thing)?|no problem|one moment|let me (?:check|look|search|take a look)(?: that| it| this)?|"
    r"i(?:'ll| will) (?:check|look|search)(?: that| it| this)?)",
    re.I,
)
_LOOKUP_PREAMBLE = re.compile(
    r"^(?:(?:好的?|那|行)[，,：:]?\s*)?(?:我|让我|我们)(?:先|来|再|这就|可以|会)?\s*"
    r"(?:帮你)?(?:查(?:一下|一查|看)?|搜(?:一下|一搜|索)?|核实(?:一下)?|确认(?:一下)?|看一下)(?!到|了|过|完|出)"
    r"|^(?:well,?\s+|then,?\s+)?(?:let me|i(?:'ll| will))\s+(?:check|look up|search|verify)\b",
    re.I,
)
_SOURCE_HEADING = re.compile(r"^(?:来源|参考(?:来源|链接|资料|文献)?|Sources?|References?)\s*[:：]?\s*$", re.I)
_ANSWER_NOTE = re.compile(r"^(?:注|注意|说明|提醒|Note|Caveat)\s*[:：]\s*", re.I)


def _normalized_text(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _safe_spoken(text: str, limit: int = _MAX_SPEECH) -> str:
    text = " ".join(text.split())
    if len(text) > limit or re.search(r"[`#*|<>\[\]]|https?://", text):
        return ""
    if _SPEECH_LABEL.search(text) or re.search(r"(?:^|[\s。；;])" + _LIST_ITEM, text):
        return ""
    return text


def _usable_spoken(text: str, question: str, *, chinese: bool, conversational: bool = False) -> str:
    text = _safe_spoken(text, VOICE_SPEECH_LIMIT if conversational else _MAX_SPEECH)
    if not text or (chinese and (len(text) > (180 if conversational else 75) or not _CHINESE_TEXT.search(text))):
        return ""
    if not chinese and len(text.split()) > (48 if conversational else 25):
        return ""
    sentences = [sentence for sentence in _SENTENCES.split(text) if sentence.strip()]
    if all(_SPOKEN_FILLER.fullmatch(sentence.rstrip("。！？.!?")) for sentence in sentences):
        return ""
    if len(sentences) > (3 if conversational else 2):
        return ""
    if conversational and re.match(r"^\s*[（(][^）)\n]+[）)]", text):
        return ""
    spoken = _normalized_text(text)
    asked = _normalized_text(question)
    if spoken == asked or (len(asked) >= 8 and asked in spoken):
        return ""
    return text


def _result_spoken(text: str, question: str, *, chinese: bool) -> str:
    if any(_LOOKUP_PREAMBLE.match(line.strip()) for line in _SENTENCES.split(text)):
        return ""
    return _usable_spoken(text, question, chinese=chinese, conversational=True)


def _first_speakable_sentence(answer: str, question: str, *, chinese: bool,
                              conversational: bool = False) -> str:
    """Use one short answer sentence when rewriting produces unusable speech."""
    return next((line for line, _ in _speakable_sentences(answer, question, chinese=chinese,
                                                         conversational=conversational)), "")


def _speakable_sentences(answer: str, question: str, *, chinese: bool,
                         conversational: bool) -> Generator[tuple[str, bool], None, None]:
    fence = None
    sources = False
    for line in answer.splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence):
                fence = None
            continue
        if line.startswith(("```", "~~~")):
            fence = line[:3]
            continue
        line = line.replace("**", "").replace("__", "")
        if _SOURCE_HEADING.fullmatch(line.lstrip("# ")):
            sources = True
            continue
        note = _ANSWER_NOTE.match(line)
        if note:
            sources = False
            line = line[note.end():]
        if sources or not line or line.startswith(("#", "|", ">")) or line.endswith((":", "：")):
            continue
        line = re.sub(r"^" + _LIST_ITEM, "", line)
        for sentence in _SENTENCES.split(line):
            if _LOOKUP_PREAMBLE.match(sentence):
                continue
            if preview := _usable_spoken(sentence, question, chinese=chinese, conversational=conversational):
                yield preview, note is not None


def _answer_preview(answer: str, question: str, *, chinese: bool) -> str:
    """Read the lead of a tool result, keeping an explicit caveat when there is room."""
    candidates = list(_speakable_sentences(answer, question, chinese=chinese, conversational=True))
    if not candidates:
        return ""
    if candidates[0][0].endswith(("？", "?")) and any(not line.endswith(("？", "?")) for line, _ in candidates[1:]):
        candidates.pop(0)
    first, *rest = candidates
    lines = [first[0]]
    note = next((sentence for sentence, is_note in rest if is_note), "")
    join = " ".join
    if note and not _usable_spoken(join([*lines, note]), question, chinese=chinese, conversational=True):
        note = ""
    for sentence, is_note in rest:
        if len(lines) >= (2 if note else 3):
            break
        if is_note:
            continue
        candidate = join([*lines, sentence] + ([note] if note else []))
        if _usable_spoken(candidate, question, chinese=chinese, conversational=True):
            lines.append(sentence)
    return join(lines + ([note] if note else []))


def _background_preview(answer: str) -> str:
    """Extract a spoken lead without reading a long path or Markdown."""
    long_reference = False
    def inline(match):
        nonlocal long_reference
        s = match[1]
        if "/" in s or chr(92) in s or len(s) > 40:
            long_reference = True
            return ""
        return s

    answer = re.sub(r"(?<!`)`([^`\n]+)`(?!`)", inline, answer)
    answer = answer.replace(chr(92) + "*", "*").replace("**", "").replace("__", "")
    chinese = bool(_CHINESE_TEXT.search(answer))
    preview = _first_speakable_sentence(answer, "", chinese=chinese)
    if preview and not long_reference:
        return preview
    fence = None
    for line in answer.splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence):
                fence = None
            continue
        if line.startswith((chr(96) * 3, "~~~")):
            fence = line[:3]
            continue
        if not line or line.startswith(("#", "|", ">")):
            continue
        line = re.sub(r"^" + _LIST_ITEM, "", line)
        for clause in re.split(r"[（(，,；;。！？!?]", line, maxsplit=3):
            if len(_normalized_text(clause)) < 5:
                continue
            if preview := _usable_spoken(clause.strip(), "", chinese=chinese):
                return preview
    return ""


class ReplyText:
    """Split the short speech block from the streamed Markdown answer."""

    def __init__(self, limit: int = _MAX_SPEECH) -> None:
        self._limit = limit
        self._buffer = ""
        self._reading_speech = False
        self._writing_answer = False

    def push(self, delta: str) -> tuple[str, str]:
        if self._writing_answer:
            return "", delta
        self._buffer += delta
        if not self._reading_speech:
            prefix = self._buffer.lstrip()
            if prefix.startswith(_OPEN):
                self._buffer = prefix[len(_OPEN):]
                self._reading_speech = True
            elif len(self._buffer) <= self._limit and _OPEN.startswith(prefix):
                return "", ""
            else:
                return "", self.finish()

        speech, delimiter, answer = self._buffer.partition(_CLOSE)
        if delimiter:
            self._buffer = ""
            self._writing_answer = True
            return _safe_spoken(speech, self._limit), answer
        if len(self._buffer) > self._limit + len(_CLOSE):
            return "", self.finish()
        return "", ""

    def finish(self) -> str:
        remainder, self._buffer = self._buffer, ""
        self._writing_answer = True
        return remainder

    def push_blocks(self, delta: str) -> Generator[tuple[str, str], None, None]:
        """Separate speech blocks that appear after tool narration or within later answer parts."""
        self._buffer += delta
        while self._buffer:
            if self._reading_speech:
                speech, delimiter, rest = self._buffer.partition(_CLOSE)
                if delimiter:
                    spoken = _safe_spoken(speech, self._limit)
                    self._buffer = rest
                    self._reading_speech = False
                    yield spoken, "" if spoken else _SPEECH_TAG.sub("", speech)
                    continue
                if len(self._buffer) <= self._limit + len(_CLOSE):
                    return
                self._reading_speech = False

            if tag := _SPEECH_TAG.search(self._buffer):
                body = self._buffer[:tag.start()]
                self._buffer = self._buffer[tag.end():]
                self._reading_speech = tag.group() == _OPEN
                if body:
                    yield "", body
                continue

            # A streamed delta can end anywhere inside an opening or closing tag.
            end = len(self._buffer)
            for start in range(max(0, end - len(_CLOSE) + 1), end):
                if _OPEN.startswith(self._buffer[start:]) or _CLOSE.startswith(self._buffer[start:]):
                    end = start
                    break
            body, self._buffer = self._buffer[:end], self._buffer[end:]
            if body:
                yield "", body
            return

    def finish_blocks(self) -> str:
        remainder = _SPEECH_TAG.sub("", self._buffer) if self._reading_speech else ""
        self._buffer = ""
        self._reading_speech = False
        return remainder


class CascadeSession:
    """The application gates input and owns the history used to start each turn."""

    def __init__(self, recognizer: Recognizer, text_model: TextModel,
                 synthesizer: Synthesizer | StreamingSynthesizer,
                 input_format: AudioFormat, output_format: AudioFormat, *, diagnostics: bool = False,
                 agent=None, agent_for=None, adapter=None, workspace=None, voice_prompt: bool = False,
                 voice_context: bool = False, rewrite_fallback: bool = False) -> None:
        self.capabilities = BackendCapabilities(
            TurnDetection.APPLICATION, input_format, output_format, True, InterruptSupport.CANCEL_GENERATION,
        )
        self._recognizer = recognizer
        self._text_model = text_model
        self._synthesizer = synthesizer
        self._pcm_block = block_frames(output_format) * output_format.bytes_per_frame
        self._bytes_per_second = output_format.sample_rate * output_format.bytes_per_frame
        self._voice_prompt = voice_prompt
        self._voice_context = voice_context
        self._rewrite_fallback = rewrite_fallback
        self._speech_limit = VOICE_SPEECH_LIMIT if voice_prompt else _MAX_SPEECH
        self._events: asyncio.Queue[BackendEvent] = asyncio.Queue(maxsize=8)
        self._tts_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-tts")
        self._tasks: set[asyncio.Task] = set()
        self._reply_task: asyncio.Task | None = None
        self._reply_id: str | None = None
        self._turn_id: int | None = None
        self._history: Sequence[Message] = ()
        self._partial = ""
        self._diagnostics = diagnostics
        self._agent = agent
        self._agent_for = agent_for
        self._adapter = adapter
        self._default_workspace = workspace or Path.cwd()
        self._workspaces = {}
        self._pending_weather: dict[str, str] = {}
        self._search_opt_out: set[str] = set()
        self._closed = False

    async def warmup(self) -> None:
        warmup = getattr(self._synthesizer, "warmup", None)
        if warmup is not None:
            await asyncio.get_running_loop().run_in_executor(self._tts_worker, warmup)

    def start_turn(self, turn_id: int, history: Sequence[Message], *, context=None) -> None:
        self._cancel_reply()
        self._turn_id = turn_id
        self._context = context
        self._history = tuple(history)
        self._partial = ""
        self._recognizer.start()

    async def push_audio(self, frame: AudioFrame) -> None:
        if self._turn_id is None:
            raise RuntimeError("Start a turn before sending audio to the cascade.")
        text = self._recognizer.accept(frame.pcm)
        if text and text != self._partial and not self._events.full():
            self._events.put_nowait(InputTranscript(self._turn_id, text))
            self._partial = text

    async def commit_turn(self, turn_id: int, *, release: asyncio.Event | None = None) -> None:
        if turn_id != self._turn_id:
            return
        committed = monotonic()
        detach = getattr(self._recognizer, "finish_job", None)
        recognition = detach() if detach is not None else self._recognizer.finish()
        self._turn_id = None
        self._schedule_reply(turn_id, recognition, self._history, committed, self._context, release)

    def start_text(self, turn_id: int, text: str, history: Sequence[Message], *, context=None) -> None:
        self._cancel_reply()
        self._turn_id = None
        self._schedule_reply(turn_id, text, tuple(history), monotonic(), context)

    def _schedule_reply(self, turn_id, recognition, history, committed, context, release=None):
        response_id = f"cascade-{turn_id}"
        self._reply_id = response_id
        token = scope.set(context)
        try:
            task = asyncio.create_task(self._reply(turn_id, response_id, recognition, history, committed, release))
        finally:
            scope.reset(token)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._reply_task = task

    async def events(self) -> AsyncGenerator[BackendEvent, None]:
        while True:
            yield await self._events.get()

    async def interrupt(self, request: Interruption) -> InterruptionResult:
        cancelled = request.response_id == self._reply_id and self._cancel_reply()
        return InterruptionResult(cancelled, context_truncated=False)

    def _cancel_reply(self) -> bool:
        return self._reply_task is not None and self._reply_task.cancel()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.to_thread(self._tts_worker.shutdown)

    async def _reply(self, turn_id: int, response_id: str, recognition: str | Callable[[], str],
                     history: Sequence[Message], committed: float, release: asyncio.Event | None = None) -> None:
        emit = self._events.put
        try:
            text = (await asyncio.to_thread(recognition) if callable(recognition) else recognition).strip()
        except Exception as exc:
            await emit(ResponseStarted(turn_id, response_id))
            await emit(ResponseFinished(response_id, FinishReason.FAILED, str(exc)))
            return
        if self._diagnostics:
            _LOG.info("latency turn=%s asr_final_ms=%.0f", turn_id, (monotonic() - committed) * 1000)
        if release is not None:
            await release.wait()
            if self._diagnostics:
                _LOG.info("latency turn=%s asr_submit_ms=%.0f", turn_id, (monotonic() - committed) * 1000)
        await emit(InputTranscript(turn_id, text, final=True))
        if not text:
            return
        await emit(ResponseStarted(turn_id, response_id))
        response = None
        current = scope.get()
        key = current.session if current else "console"
        pending_weather = self._pending_weather.pop(key, "")
        previous_opt_out = key in self._search_opt_out
        self._search_opt_out.discard(key)
        agent = self._agent_for(current.session) if current and self._agent_for else self._agent
        if raw_path := workspace_candidate(text):
            event("tool", name="workspace")
            if agent is None and self._adapter is None:
                msg = "这是本机路径。先在配置里开启 Agent，才能把它设为工作区。"
                response = msg, msg
            else:
                try:
                    selected = await asyncio.to_thread(resolve_workspace, raw_path)
                    if agent is not None:
                        agent.set_workspace(selected)
                    if self._adapter is not None:
                        self._workspaces[key] = selected
                except ValueError as exc:
                    response = str(exc), str(exc)
                else:
                    if current:
                        current.hub.event(current.session, current.turn, "workspace", path=str(selected))
                    response = f"本会话的只读工作区：{selected}。接下来可以问「看看这个目录」。", "只读工作区已切换。你可以问我这个目录里有什么。"
        elif match := disk_request(text):
            if agent is not None:
                agent.clear_pending()
            event("tool", name="disk_space")
            response = await asyncio.to_thread(describe_disk_space, match["drive"])
        elif self._adapter is not None:
            if text.strip().rstrip("。！!").strip() in ("取消后台任务", "停止当前任务"):
                try:
                    await self._adapter.cancel(key)
                except Exception:
                    msg = "没有确认后台已停止。"
                else:
                    msg = "已请求停止当前任务。"
                response = msg, msg
            else:
                if needs_weather_city(text):
                    self._pending_weather[key] = text
                    msg = "你想查哪个城市的天气？"
                    response = msg, msg
                else:
                    weather_context = pending_weather if pending_weather and is_weather_city_reply(text) else ""
                    inherited_opt_out = previous_opt_out and corrects_previous_input(text)
                    if declines_public_search(text) or inherited_opt_out:
                        self._search_opt_out.add(key)
                    allow_web = permits_public_search(text) and not inherited_opt_out
                    await self._direct_reply(response_id, key, text, history, turn_id, allow_web=allow_web,
                                             weather_context=weather_context)
                    return
        else:
            response = agent.submit(text) if agent is not None else None
            route = route_candidate(text) if agent is not None else "chat"
            if response is None and route == "direct":
                response = agent.submit(text, routed=True)
            elif response is None:
                names = set()
                if route == "classify":
                    names.add("project_read")
                if current is not None and wants_public_search(text):
                    if getattr(self._text_model, "supports_web_search", False):
                        names.add("web_search")
                    else:
                        response = ("当前聊天端点没有配置联网搜索。", "当前没有可用的联网搜索。")
                if response is None and names and current is not None:
                    chosen = await self._choose_tool(text, names)
                    if chosen is not None and chosen[0] == "project_read":
                        response = agent.submit(text, routed=True)
                    elif chosen is not None and chosen[0] == "web_search":
                        response = await self._search(chosen[1]["query"].strip())
                    elif "web_search" in names:
                        msg = "这次没有执行联网搜索。请明确说要查什么公开信息。"
                        response = msg, msg
                elif response is None and route == "classify" and await self._should_delegate(text):
                    response = agent.submit(text, routed=True)
        if response is not None:
            answer, spoken = response
            if answer != spoken and spoken == "后台任务完成，详细结果在屏幕上。":
                spoken = _background_preview(answer) or spoken
            try:
                await emit(TextDelta(response_id, TextChannel.ANSWER, answer))
                await emit(TextFinished(response_id, TextChannel.ANSWER))
                await emit(TextDelta(response_id, TextChannel.SPOKEN, spoken))
                await emit(TextFinished(response_id, TextChannel.SPOKEN))
                await self._speak(response_id, spoken)
            except Exception as exc:
                await emit(ResponseFinished(response_id, FinishReason.FAILED, str(exc)))
            else:
                await emit(ResponseFinished(response_id, FinishReason.COMPLETED))
            return
        event("tool", name="chat")
        reply = ReplyText(self._speech_limit)
        speaking = None
        spoken_text = ""
        answer_parts: list[str] = []
        chinese = _CHINESE_TEXT.search(text) is not None
        instructions = Message("system", VOICE_SYSTEM_PROMPT) if self._voice_prompt else (
            _CHINESE_INSTRUCTIONS if chinese else _INSTRUCTIONS)
        try:
            requested = monotonic()
            first_text = True
            stream = self._text_model.stream((instructions, *history, Message("user", text)))
            # Closing the iterator on interruption also closes the HTTP stream.
            async with aclosing(stream):
                async for delta in stream:
                    if first_text and self._diagnostics:
                        _LOG.info("latency turn=%s llm_first_delta_ms=%.0f", turn_id, (monotonic() - requested) * 1000)
                    first_text = False
                    spoken, answer = reply.push(delta)
                    if spoken := _usable_spoken(spoken, text, chinese=chinese, conversational=self._voice_prompt):
                        spoken_text = spoken
                        await emit(TextDelta(response_id, TextChannel.SPOKEN, spoken))
                        await emit(TextFinished(response_id, TextChannel.SPOKEN))
                        speaking = asyncio.create_task(self._speak(response_id, spoken))
                    if answer:
                        answer_parts.append(answer)
                        await emit(TextDelta(response_id, TextChannel.ANSWER, answer))
            if remaining := reply.finish():
                answer_parts.append(remaining)
                await emit(TextDelta(response_id, TextChannel.ANSWER, remaining))
            if not (written := "".join(answer_parts).strip()):
                if not spoken_text:
                    raise RuntimeError("The text model returned an empty reply.")
                await emit(TextDelta(response_id, TextChannel.ANSWER, spoken_text))
            await emit(TextFinished(response_id, TextChannel.ANSWER))
            if speaking is None:
                fallback = ""
                if self._rewrite_fallback:
                    with suppress(Exception):
                        preview = await self._write_spoken_preview(written, chinese=chinese)
                        fallback = _usable_spoken(preview, text, chinese=chinese)
                if not fallback:
                    fallback = _first_speakable_sentence(written, text, chinese=chinese,
                                                        conversational=self._voice_prompt)
                if not fallback:
                    fallback = "细节我放在屏幕上了。" if chinese else "The details are on screen."
                await emit(TextDelta(response_id, TextChannel.SPOKEN, fallback))
                await emit(TextFinished(response_id, TextChannel.SPOKEN))
                speaking = asyncio.create_task(self._speak(response_id, fallback))
            await speaking
        except Exception as exc:
            await emit(ResponseFinished(response_id, FinishReason.FAILED, str(exc)))
        else:
            await emit(ResponseFinished(response_id, FinishReason.COMPLETED))
        finally:
            if speaking is not None:
                speaking.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await speaking

    async def _direct_reply(self, response_id, key, text, history, turn_id, *, allow_web, weather_context):
        emit = self._events.put
        name = self._adapter.name
        event("tool", name=f"{name} 直连")
        context = "\n\n".join(message.content for message in history if message.role == "system")
        if allow_web:
            context = "\n".join(filter(None, (context, f"本机日期是 {date.today().isoformat()}。查询时核对资料日期。")))
        if weather_context:
            context += f"\n上一轮天气问题（用户原话）：{weather_context!r}。本轮补充城市时，按上一轮的时间范围查询。"
        recovery_history = tuple((message.role, message.content) for message in history
                                 if self._voice_context and message.role in ("user", "assistant"))
        request = AgentRequest(key, self._workspaces.get(key, self._default_workspace), text, allow_web,
                               VOICE_SYSTEM_PROMPT if self._voice_prompt else None, context, recovery_history)
        reply = ReplyText(VOICE_SPEECH_LIMIT)
        pieces = []
        speech_queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        progress_tool = ""
        spoken_text = ""
        latest_speech = ""
        result_start = 0
        chinese = _CHINESE_TEXT.search(text) is not None
        used_tool = False
        running_tools = set()
        tool_error = False
        blocked_search = False
        missing_answer = False
        requested = monotonic()
        first_text = True

        async def play_speech():
            pcm_bytes = 0
            while (line := await speech_queue.get()) is not None:
                await emit(TextDelta(response_id, TextChannel.SPOKEN, line))
                pcm_bytes = await self._speak(response_id, line, pcm_offset=pcm_bytes, finish=False)
            await emit(TextFinished(response_id, TextChannel.SPOKEN))
            await emit(AudioFinished(response_id))

        def announce_progress():
            nonlocal progress_timer
            progress_timer = None
            if chinese:
                wording = "还在查资料，稍等一下。" if progress_tool == "voice_web_search" else "还在处理，稍等一下。"
            else:
                wording = "I'm still looking that up." if progress_tool == "voice_web_search" else "I'm still working on that."
            if self._diagnostics:
                _LOG.info("Queued a spoken progress notice for turn %s", turn_id)
            speech_queue.put_nowait(wording)

        progress_timer = loop.call_later(_REPLY_PROGRESS_DELAY, announce_progress)

        def queue_answer(line):
            nonlocal progress_timer
            if progress_timer is not None:
                progress_timer.cancel()
                progress_timer = None
            speech_queue.put_nowait(line)

        async def write(answer):
            if answer and (pieces or answer.strip()):
                pieces.append(answer)
                await emit(TextDelta(response_id, TextChannel.ANSWER, answer))

        speaking = asyncio.create_task(play_speech())
        try:
            async with aclosing(self._adapter.stream(request)) as stream:
                async for item in stream:
                    if item.kind == "text":
                        if first_text and self._diagnostics:
                            _LOG.info("latency turn=%s llm_first_delta_ms=%.0f", turn_id, (monotonic() - requested) * 1000)
                        first_text = False
                        for spoken, answer in reply.push_blocks(item.text):
                            if spoken and not spoken_text:
                                latest_speech = spoken
                                if not running_tools:
                                    if spoken_text := _result_spoken(spoken, text, chinese=chinese):
                                        queue_answer(spoken_text)
                            await write(answer)
                    elif item.kind == "tool":
                        tool_key = item.tool_id or item.name
                        if item.state == "running":
                            running_tools.add(tool_key)
                        else:
                            running_tools.discard(tool_key)
                        if item.state == "running" or (not used_tool and not spoken_text):
                            await write(reply.finish_blocks())
                            latest_speech = ""
                            spoken_text = ""
                            result_start = len(pieces)
                        used_tool = True
                        tool_error |= item.state in ("error", "blocked")
                        blocked_search |= item.name == "voice_web_search" and item.state == "blocked"
                        if item.state == "running" and progress_timer is not None and not spoken_text:
                            progress_tool = item.name
                            deadline = loop.time() + _TOOL_PROGRESS_DELAY
                            if deadline < progress_timer.when():
                                progress_timer.cancel()
                                progress_timer = loop.call_at(deadline, announce_progress)
                        label = f"{name} · {item.name or '工具'}"
                        event("task", state="running", label=label,
                              detail={"running": "正在调用工具", "error": "工具调用失败，正在生成说明",
                                      "blocked": "本轮未授权网页搜索。"}.get(
                                  item.state, "工具已返回，正在继续生成回答"))
                    elif item.kind == "usage":
                        event("agent_usage", data=item.usage)
            await write(reply.finish_blocks())
            answer = "".join(pieces[result_start:]).strip()
            if not answer:
                answer = spoken_text or latest_speech
                if not answer:
                    missing_answer = True
                    _LOG.warning("OpenCode returned no visible answer for turn %s (web blocked=%s)", turn_id, blocked_search)
                    if blocked_search:
                        answer = "这轮没有联网，也没拿到可以播报的回答。" if chinese else "I didn't search the web or get an answer to read out."
                    elif used_tool:
                        answer = "这次查询没有返回结果。" if chinese else "The search didn't return an answer this time."
                    else:
                        answer = "刚才没收到回答，你可以再说一次。" if chinese else "I didn't get an answer. Could you say that again?"
                await write(answer)
            await emit(TextFinished(response_id, TextChannel.ANSWER))
            if not spoken_text:
                preview = _result_spoken(latest_speech, text, chinese=chinese)
                if not preview:
                    preview = _answer_preview(answer, text, chinese=chinese)
                if not preview:
                    preview = _answer_preview(latest_speech, text, chinese=chinese)
                if not preview:
                    preview = "这次没拿到可以播报的结果。" if chinese else "I didn't get a result I could read out."
                queue_answer(preview)
            if not missing_answer and asks_for_weather_location("".join(pieces) + spoken_text):
                self._pending_weather[key] = weather_context or text
            speech_queue.put_nowait(None)
            await speaking
        except asyncio.CancelledError:
            if used_tool:
                event("task", state="cancelled", detail="当前轮已被打断。")
            raise
        except Exception as exc:
            if used_tool:
                event("task", state="failed", detail=str(exc)[:240])
            await emit(ResponseFinished(response_id, FinishReason.FAILED, str(exc)))
        else:
            if used_tool:
                if missing_answer:
                    event("task", state="failed", detail="没有收到可播报的工具回复。")
                else:
                    event("task", state="completed", detail="有工具调用失败，详见回答。" if tool_error else "工具任务已完成。")
            await emit(ResponseFinished(response_id, FinishReason.COMPLETED))
        finally:
            if progress_timer is not None:
                progress_timer.cancel()
            if not speaking.done():
                speaking.cancel()
            await asyncio.gather(speaking, return_exceptions=True)

    async def _choose_tool(self, text, names):
        try:
            async with asyncio.timeout(8):
                chosen = await self._text_model.choose_tool((Message("system", TOOL_PROMPT), Message("user", text)),
                                                            functions(names))
            if not chosen or chosen[0] not in names:
                return None
            name, args = chosen
            if name == "project_read" and not args:
                return chosen
            if name == "web_search" and set(args) == {"query"} and valid_query(args["query"]):
                return chosen
        except Exception:
            if self._diagnostics:
                _LOG.info("Typed tool selection unavailable")
        return None

    async def _search(self, query):
        event("tool", name="web_search")
        event("task", state="searching", label="检索公开网页")
        try:
            results = await self._text_model.search_web(query)
            rows = []
            for r in results[:4]:
                title, url, snippet = str(r.get("title", "")), str(r.get("url", "")), str(r.get("snippet", ""))
                if url.startswith(("https://", "http://")) and title:
                    rows.append((title[:160], url[:650], snippet[:320]))
            event("task", state="completed", detail=f"收到 {len(rows)} 条公开结果。")
            if not rows:
                return "没有查到结果。", "没有查到结果。"
            written = "\n\n".join(f"{title}\n{url}\n{snippet}" for title, url, snippet in rows)
            spoken = _safe_spoken(rows[0][0][:52]) or "结果在屏幕上。"
            return written, "查到了。第一条是：" + spoken
        except Exception:
            event("task", state="failed", detail="搜索接口未返回结果。")
            return "联网搜索请求失败，没有可核实的结果。", "这次联网搜索失败了。"

    async def _should_delegate(self, text: str) -> bool:
        try:
            answer = ""
            async with asyncio.timeout(4):
                stream = self._text_model.stream((Message("system", ROUTING_PROMPT), Message("user", text)))
                async with aclosing(stream):
                    async for piece in stream:
                        answer += piece
                        if len(answer) > 40:
                            return False
            return answer.strip() == "OPEN_CODE"
        except Exception:
            if self._diagnostics:
                _LOG.info("Background routing unavailable; using ordinary chat")
            return False

    def announce_background(self, turn_id: int, *, context=None) -> bool:
        agent = self._agent_for(context.session) if context and self._agent_for else self._agent
        if agent is None or self._closed or self._turn_id is not None:
            return False
        if self._reply_task is not None and not self._reply_task.done():
            return False
        if not (notice := agent.take_announcement()):
            return False
        answer, summary = notice
        spoken = _background_preview(answer)
        if spoken:
            spoken = "后台任务完成。" + spoken
        else:
            spoken = summary
        response_id = f"background-{turn_id}"
        self._reply_id = response_id
        task = asyncio.create_task(self._announce(turn_id, response_id, spoken))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._reply_task = task
        return True

    async def _announce(self, turn_id: int, response_id: str, spoken: str) -> None:
        emit = self._events.put
        try:
            await emit(ResponseStarted(turn_id, response_id))
            await emit(TextDelta(response_id, TextChannel.SPOKEN, spoken))
            await emit(TextFinished(response_id, TextChannel.SPOKEN))
            await self._speak(response_id, spoken)
        except Exception as exc:
            await emit(ResponseFinished(response_id, FinishReason.FAILED, str(exc)))
        else:
            await emit(ResponseFinished(response_id, FinishReason.COMPLETED))

    async def _write_spoken_preview(self, answer: str, *, chinese: bool) -> str:
        instructions = _CHINESE_SPOKEN_INSTRUCTIONS if chinese else _SPOKEN_INSTRUCTIONS
        messages = (instructions, Message("user", answer))
        wording = ""
        async with aclosing(self._text_model.stream(messages)) as pieces:
            async for piece in pieces:
                wording += piece
                if len(wording) > _MAX_SPEECH:
                    # Keep complete sentences when a model ignores the requested length.
                    shortened = re.match(r".*[。！？.!?]", wording[:_MAX_SPEECH], flags=re.S)
                    wording = shortened[0] if shortened else ""
                    break
        instructions_used = {_normalized_text(sentence) for sentence in _SENTENCES.split(instructions.content)}
        return " ".join(sentence.strip() for sentence in _SENTENCES.split(wording)
                        if _normalized_text(sentence) not in instructions_used)

    async def _speak(self, response_id: str, text: str, *, pcm_offset: int = 0, finish: bool = True) -> int:
        loop = asyncio.get_running_loop()
        started = monotonic()
        pcm_bytes = pcm_offset
        stream_pcm = getattr(self._synthesizer, "stream_pcm", None)
        if stream_pcm is None:
            audio = await loop.run_in_executor(self._tts_worker, self._synthesizer.synthesize, text)
            await self._enqueue_pcm(response_id, audio)
            if audio:
                pcm_bytes += len(audio)
                await self._events.put(SpokenSegmentFinished(response_id, text, ceil(pcm_bytes * 1000 / self._bytes_per_second)))
        else:
            first = True
            for sentence in _SENTENCES.split(text):
                sentence = sentence.strip()
                if not sentence:
                    continue
                stream = stream_pcm(sentence)
                start_bytes = pcm_bytes
                try:
                    while (audio := await loop.run_in_executor(self._tts_worker, next, stream, None)) is not None:
                        if not audio:
                            continue
                        if first and self._diagnostics:
                            _LOG.info("latency response=%s tts_first_pcm_ms=%.0f",
                                      response_id, (monotonic() - started) * 1000)
                        first = False
                        pcm_bytes += len(audio)
                        await self._enqueue_pcm(response_id, audio)
                finally:
                    # Finish/close on the same worker, after any already-running CUDA step.
                    self._tts_worker.submit(stream.close)
                if pcm_bytes > start_bytes:
                    await self._events.put(SpokenSegmentFinished(response_id, sentence,
                                                                 ceil(pcm_bytes * 1000 / self._bytes_per_second)))
            if first:
                raise RuntimeError("TTS produced no audio.")
        if finish:
            await self._events.put(AudioFinished(response_id))
        return pcm_bytes

    async def _enqueue_pcm(self, response_id: str, audio: bytes) -> None:
        for start in range(0, len(audio), self._pcm_block):
            await self._events.put(AudioDelta(response_id, audio[start:start + self._pcm_block]))
