# ABOUTME: Tests for the voice-gateway client against a real local WebSocket server that speaks the gateway's
# ABOUTME: streaming protocol: config once per session, microphone audio until the question, then the answer audio.
import json
import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest
from websockets.sync.server import serve

from orca_talkback.gateway import (
    GatewayError,
    GatewaySession,
    NoQuestion,
    pcm16,
    resampled,
    ws_url,
)

ANSWER_PCM = (np.ones(2400, dtype=np.int16) * 1000).tobytes()  # 0.1 s at 24 kHz


class FakeGateway:
    """A local stand-in for the voice gateway: answers once it has heard enough microphone audio."""

    def __init__(self, behaviour: str = "answer", heard_bytes: int = 8192) -> None:
        self.configs: list[dict] = []
        self.audio_bytes = 0
        self.connections = 0
        self.behaviour = behaviour
        self.heard_bytes = heard_bytes
        self.server = serve(self.handle, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}/ws/voice"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def handle(self, ws) -> None:
        self.connections += 1
        self.configs.append(json.loads(ws.recv()))
        ws.send(json.dumps({"type": "status", "state": "listening", "streaming": True, "language": "en"}))
        heard = 0
        for message in ws:
            if not isinstance(message, bytes):
                continue
            heard += len(message)
            self.audio_bytes += len(message)
            if heard < self.heard_bytes:
                continue
            heard = 0
            if self.behaviour == "silent":
                continue
            if self.behaviour == "error":
                ws.send(json.dumps({"type": "error", "message": "STT failed"}))
                continue
            ws.send(json.dumps({"type": "status", "state": "processing"}))
            ws.send(json.dumps({"type": "transcript", "role": "user", "text": "Why did it fail?"}))
            for seq in range(2):
                ws.send(json.dumps({"type": "audio.start", "epoch": 0, "seq": seq, "sample_rate": 24000, "tier": "gpu", "text": "x"}))
                ws.send(ANSWER_PCM)
                ws.send(json.dumps({"type": "audio.end", "epoch": 0, "seq": seq}))
            ws.send(json.dumps({"type": "transcript", "role": "assistant", "text": "The database was down."}))
            ws.send(json.dumps({"type": "status", "state": "listening"}))
            ws.send(json.dumps({"type": "turn_complete"}))

    def close(self) -> None:
        self.server.shutdown()


@pytest.fixture
def gateway() -> Iterator[FakeGateway]:
    running = FakeGateway()
    yield running
    running.close()


class FakeMicrophone:
    """Feeds 32 ms chunks of quiet audio from its own thread, as sounddevice's callback would."""

    def __init__(self) -> None:
        self.opened = 0
        self.closed = 0

    def __call__(self, on_chunk):
        microphone = self
        microphone.opened += 1
        stop = threading.Event()

        class Stream:
            def start(self):
                def feed():
                    while not stop.is_set():
                        on_chunk(np.full(512, 0.01, dtype=np.float32))
                        time.sleep(0.005)
                threading.Thread(target=feed, daemon=True).start()

            def stop(self):
                stop.set()

            def close(self):
                microphone.closed += 1

        return Stream()


class Player:
    """Collects what would be played, like Speaker.play_audio but without a sound card."""

    def __init__(self) -> None:
        self.items: list[tuple[np.ndarray, int]] = []
        self.done = threading.Event()

    def __call__(self, audio) -> None:
        def consume():
            for item in audio:
                self.items.append(item)
            self.done.set()
        threading.Thread(target=consume, daemon=True).start()


CONFIG = {"type": "config", "sample_rate": 16000, "streaming": True, "language": "en", "model": "m"}


def test_one_turn_streams_the_question_and_plays_the_answer(gateway):
    session = GatewaySession(gateway.url, CONFIG, log=lambda line: None)
    microphone, player = FakeMicrophone(), Player()
    try:
        result = session.ask(microphone, player)
    finally:
        session.close()
    assert (result.question, result.answer) == ("Why did it fail?", "The database was down.")
    assert gateway.configs == [CONFIG]
    assert gateway.audio_bytes >= 8192
    assert (microphone.opened, microphone.closed) == (1, 1)
    assert player.done.wait(2)
    assert sum(len(samples) for samples, _ in player.items) == 4800
    assert {rate for _, rate in player.items} == {24000}
    assert player.items[0][0].dtype == np.float32


def test_later_questions_reuse_the_session_so_the_gateway_remembers_them(gateway):
    session = GatewaySession(gateway.url, CONFIG, log=lambda line: None)
    try:
        session.ask(FakeMicrophone(), Player())
        session.ask(FakeMicrophone(), Player())
    finally:
        session.close()
    assert gateway.connections == 1
    assert len(gateway.configs) == 1


def test_a_gateway_error_before_the_question_is_a_gateway_error():
    failing = FakeGateway(behaviour="error")
    session = GatewaySession(failing.url, CONFIG, log=lambda line: None)
    microphone = FakeMicrophone()
    try:
        with pytest.raises(GatewayError, match="STT failed"):
            session.ask(microphone, Player())
    finally:
        session.close()
        failing.close()
    assert microphone.closed == 1


def test_hearing_no_question_in_time_is_a_gateway_error():
    silent = FakeGateway(behaviour="silent")
    session = GatewaySession(silent.url, CONFIG, log=lambda line: None, listen_seconds=0.5)
    microphone = FakeMicrophone()
    try:
        with pytest.raises(NoQuestion):
            session.ask(microphone, Player())
    finally:
        session.close()
        silent.close()
    assert microphone.closed == 1


def test_an_unreachable_gateway_is_a_gateway_error():
    session = GatewaySession("ws://127.0.0.1:9/ws/voice", CONFIG, log=lambda line: None)
    with pytest.raises(GatewayError):
        session.ask(FakeMicrophone(), Player())


def test_microphone_audio_is_sent_as_16_bit_pcm():
    assert pcm16(np.array([0.0, 0.5, -1.0, 2.0], dtype=np.float32)) == np.array(
        [0, 16383, -32767, 32767], dtype="<i2",
    ).tobytes()


def test_answer_audio_at_another_rate_is_resampled_to_the_first_rate():
    samples = np.ones(2205, dtype=np.float32)
    assert len(resampled(samples, 22050, 24000)) == 2400
    assert resampled(samples, 24000, 24000) is samples


def test_only_websocket_addresses_are_accepted():
    assert ws_url("ws://127.0.0.1:8007/ws/voice") == "ws://127.0.0.1:8007/ws/voice"
    assert ws_url("wss://voice.example/ws/voice") == "wss://voice.example/ws/voice"
    for bad in ("http://127.0.0.1:8007/ws/voice", "127.0.0.1:8007", "ws://"):
        with pytest.raises(ValueError):
            ws_url(bad)
