# ABOUTME: Client for a streaming voice gateway (speech detection, speech-to-text, LLM and speech behind one
# ABOUTME: WebSocket): streams the microphone until the gateway has the question, then plays its spoken answer.
"""One voice-gateway session per conversation, one `ask` per spoken question.

The session's config (model, system prompt, language) is sent once when it opens; the gateway keeps the
spoken questions and answers, so later questions in the same session can refer to earlier ones. The
microphone is open only while a question is being asked; the answer arrives as 16-bit PCM and is handed
to the speaker, so barge-in and echo cancellation work on it like on any other reply.
"""

import json
import queue
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect as websocket_connect

LISTEN_SECONDS = 15.0
ANSWER_SECONDS = 30.0
OPEN_TIMEOUT_SECONDS = 5.0
# What the gateway sends when an audio.start did not say otherwise.
DEFAULT_ANSWER_RATE = 24000

OpenInput = Callable[[Callable[[np.ndarray], None]], Any]
Play = Callable[[Iterable[tuple[np.ndarray, int]]], None]


class GatewayError(Exception):
    """The gateway could not be reached, refused, failed, or heard no question."""


class NoQuestion(GatewayError):
    """The microphone was open, but the gateway heard no question in time."""


def ws_url(value: str) -> str:
    """A voice-gateway address; only the websocket schemes ws and wss are accepted (wss where the gateway has TLS)."""
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
        raise ValueError(f"not a websocket address: {value!r}")
    return value


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


def pcm16(samples: np.ndarray) -> bytes:
    """Microphone samples (float, -1..1) as the little-endian 16-bit PCM the gateway expects."""
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def resampled(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Samples at another rate, by linear interpolation; one answer may mix voices with different rates."""
    if from_rate == to_rate or len(samples) == 0:
        return samples
    length = round(len(samples) * to_rate / from_rate)
    positions = np.linspace(0, len(samples) - 1, length)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)


class GatewaySession:
    def __init__(
        self,
        url: str,
        config: dict,
        connect: Callable[..., Any] = websocket_connect,
        log: Callable[[str], None] = print,
        listen_seconds: float = LISTEN_SECONDS,
        answer_seconds: float = ANSWER_SECONDS,
    ) -> None:
        self._url = url
        self._config = config
        self._connect = connect
        self._log = log
        self._listen_seconds = listen_seconds
        self._answer_seconds = answer_seconds
        self._ws: Any = None
        # The connection is a context manager; the stack keeps it open across questions until close().
        self._stack = ExitStack()

    def ask(self, open_input: OpenInput, play: Play) -> Turn:
        """Listen for one spoken question and play the answer; the session stays open for the next one."""
        ws = self._connection()
        try:
            question = self._listen(ws, open_input)
            answer = self._answer(ws, play)
        except (OSError, WebSocketException) as error:
            self.close()
            raise GatewayError(f"the voice gateway connection broke: {error}") from None
        except GatewayError:
            self.close()
            raise
        return Turn(question, answer)

    def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is None:
            return
        try:
            ws.send(json.dumps({"type": "end"}))
        except (OSError, WebSocketException):
            self._log("[ask] the gateway session was already gone")
        finally:
            self._stack.close()
            self._stack = ExitStack()

    def _connection(self) -> Any:
        if self._ws is not None:
            return self._ws
        try:
            ws = self._stack.enter_context(self._connect(self._url, open_timeout=OPEN_TIMEOUT_SECONDS, max_size=None))
            ws.send(json.dumps(self._config))
            ready = json.loads(ws.recv(timeout=OPEN_TIMEOUT_SECONDS))
        except (OSError, WebSocketException, TimeoutError, ValueError) as error:
            self._stack.close()
            self._stack = ExitStack()
            raise GatewayError(f"the voice gateway is not reachable: {error}") from None
        if not isinstance(ready, dict) or ready.get("type") != "status":
            self._stack.close()
            self._stack = ExitStack()
            raise GatewayError(f"the voice gateway did not accept the session: {ready}")
        self._ws = ws
        return ws

    def _listen(self, ws: Any, open_input: OpenInput) -> str:
        heard = threading.Event()
        chunks: queue.Queue[bytes] = queue.Queue()

        def on_chunk(samples: np.ndarray) -> None:
            if not heard.is_set():
                chunks.put(pcm16(samples))

        def send_microphone() -> None:
            while not heard.is_set():
                try:
                    chunk = chunks.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    ws.send(chunk)
                except (OSError, WebSocketException):
                    return

        sender = threading.Thread(target=send_microphone, name="gateway-microphone", daemon=True)
        stream = open_input(on_chunk)
        deadline = time.monotonic() + self._listen_seconds
        try:
            stream.start()
            sender.start()
            self._log("[ask] listening")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise NoQuestion("heard no question in time")
                try:
                    message = ws.recv(timeout=remaining)
                except TimeoutError:
                    raise NoQuestion("heard no question in time") from None
                if isinstance(message, bytes):
                    continue
                event = json.loads(message)
                if event.get("type") == "error":
                    raise GatewayError(str(event.get("message") or "the voice gateway failed"))
                if event.get("type") == "status" and event.get("state") == "processing":
                    heard.set()  # the gateway heard the end of the question: stop sending
                if event.get("type") == "transcript" and event.get("role") == "user":
                    return str(event.get("text") or "")
        finally:
            heard.set()
            self._close_microphone(stream)
            if sender.is_alive():
                sender.join(timeout=1)

    def _close_microphone(self, stream: Any) -> None:
        try:
            try:
                stream.stop()
            finally:
                stream.close()
        except Exception as error:
            # A microphone that fails to close is no reason to lose the answer.
            self._log(f"[ask] closing the microphone failed: {error!r}")

    def _answer(self, ws: Any, play: Play) -> str:
        audio: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()

        def answer_audio() -> Iterator[tuple[np.ndarray, int]]:
            while (item := audio.get()) is not None:
                yield item

        play(answer_audio())
        rate = DEFAULT_ANSWER_RATE
        play_rate: int | None = None
        answer = ""
        try:
            while True:
                try:
                    message = ws.recv(timeout=self._answer_seconds)
                except TimeoutError:
                    raise GatewayError("the answer stopped arriving") from None
                if isinstance(message, bytes):
                    play_rate = play_rate or rate
                    samples = np.frombuffer(message, dtype="<i2").astype(np.float32) / 32768.0
                    audio.put((resampled(samples, rate, play_rate), play_rate))
                    continue
                event = json.loads(message)
                kind = event.get("type")
                if kind == "audio.start":
                    rate = int(event.get("sample_rate") or DEFAULT_ANSWER_RATE)
                elif kind == "transcript" and event.get("role") == "assistant":
                    answer = str(event.get("text") or "")
                elif kind == "error":
                    self._log(f"[ask] the gateway reported: {event.get('message')}")
                elif kind == "turn_complete":
                    return answer
        finally:
            audio.put(None)
