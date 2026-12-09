# ABOUTME: Tests for on-demand summaries: the request sent to an OpenAI-compatible endpoint, reading its
# ABOUTME: streamed answer from a real local HTTP server, the key command, and the sentences that get spoken.
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from orca_talkback.__main__ import parse_args
from orca_talkback.summary import (
    SummaryError,
    endpoint_url,
    read_key,
    stream_summary,
    summary_request,
    summary_sentences,
)


def sse(*chunks: dict, done: bool = True) -> bytes:
    """A streamed chat completion as an OpenAI-compatible server sends it."""
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def delta(**fields: str) -> dict:
    return {"choices": [{"index": 0, "delta": fields}]}


class Endpoint:
    """A local chat-completions server that answers with a fixed body and records each request."""

    def __init__(self, body: bytes = b"", status: int = 200, delay: float = 0.0) -> None:
        self.requests: list[tuple[str, dict, dict]] = []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                endpoint.requests.append((self.path, dict(self.headers), payload))
                time.sleep(delay)
                self.send_response(status)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint() -> Iterator[Endpoint]:
    running = Endpoint(sse(delta(content="I fixed the login form. "), delta(content="All tests pass.")))
    yield running
    running.close()


def test_the_request_asks_for_a_short_spoken_summary_of_the_reply():
    request = summary_request("The full reply.", model="some-model")
    assert request["model"] == "some-model"
    assert request["stream"] is True
    assert 200 < request["max_tokens"] <= 400
    assert request["messages"][0]["role"] == "system"
    assert "two to four" in request["messages"][0]["content"]
    assert request["messages"][1]["role"] == "user"


def test_the_reply_is_quoted_so_the_model_retells_it_instead_of_answering_it():
    user_message = summary_request("I fixed the login form.", model="m")["messages"][1]["content"]
    assert "<reply>\nI fixed the login form.\n</reply>" in user_message
    assert "as the agent" in user_message
    assert user_message.index("</reply>") < user_message.index("as the agent")


def test_extra_fields_are_merged_into_the_request():
    request = summary_request("Reply.", model="m", extra_body={"chat_template_kwargs": {"thinking": False}})
    assert request["chat_template_kwargs"] == {"thinking": False}


def test_the_streamed_answer_comes_back_piece_by_piece(endpoint):
    pieces = list(stream_summary(endpoint.url, "the-key", summary_request("Reply.", model="m"), timeout=5))
    assert pieces == ["I fixed the login form. ", "All tests pass."]
    path, headers, payload = endpoint.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer the-key"
    assert payload["model"] == "m"


def test_no_key_sends_no_authorization(endpoint):
    list(stream_summary(endpoint.url, "", summary_request("Reply.", model="m"), timeout=5))
    assert "Authorization" not in endpoint.requests[0][1]


def test_the_models_reasoning_is_not_spoken():
    server = Endpoint(sse(delta(reasoning_content="Let me think."), delta(content="Done.")))
    try:
        assert list(stream_summary(server.url, "", summary_request("Reply.", model="m"), timeout=5)) == ["Done."]
    finally:
        server.close()


def test_a_refused_request_is_a_summary_error_without_the_key():
    server = Endpoint(b'{"error": "bad key"}', status=401)
    try:
        with pytest.raises(SummaryError) as raised:
            list(stream_summary(server.url, "secret-key", summary_request("Reply.", model="m"), timeout=5))
        assert "401" in str(raised.value)
        assert "secret-key" not in str(raised.value)
    finally:
        server.close()


def test_a_slow_endpoint_times_out():
    server = Endpoint(sse(delta(content="Too late.")), delay=2.0)
    try:
        with pytest.raises(SummaryError):
            list(stream_summary(server.url, "", summary_request("Reply.", model="m"), timeout=0.5))
    finally:
        server.close()


def test_only_http_endpoints_are_accepted():
    assert endpoint_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    for bad in ("file:///etc/passwd", "127.0.0.1:8000", "ftp://host/v1"):
        with pytest.raises(ValueError):
            endpoint_url(bad)


def test_the_key_comes_from_the_key_command():
    assert read_key("echo the-key") == "the-key"


def test_a_failing_key_command_is_a_summary_error():
    with pytest.raises(SummaryError):
        read_key("false")
    with pytest.raises(SummaryError):
        read_key("true")  # prints nothing
    with pytest.raises(SummaryError):
        read_key("/nonexistent/key-command")


def test_the_summary_is_spoken_sentence_by_sentence(endpoint):
    sentences = summary_sentences(
        "## Result\nI changed `login.ts`.\n\n```ts\nconst a = 1\n```", url=endpoint.url, model="m",
    )
    assert list(sentences) == ["I fixed the login form.", "All tests pass."]
    sent_reply = endpoint.requests[0][2]["messages"][1]["content"]
    assert "const a = 1" not in sent_reply  # code is stripped before it is sent


def test_a_reply_with_its_own_spoken_line_needs_no_model(endpoint):
    reply = "Long reply.\n\n[//]: # (spoken: I already said it myself. Nothing else to add here.)"
    assert list(summary_sentences(reply, url=endpoint.url, model="m")) == [
        "I already said it myself.", "Nothing else to add here.",
    ]
    assert endpoint.requests == []


def test_summary_flags_are_off_by_default():
    args = parse_args([])
    assert args.summary_url is None
    assert args.summary_model is None
    assert args.summary_by_default is False


def test_summaries_can_replace_the_normal_reading():
    assert parse_args(["--summary-by-default"]).summary_by_default is True


def test_summary_flags_parse():
    args = parse_args([
        "--summary-url", "http://127.0.0.1:8000/v1", "--summary-model", "m",
        "--summary-key-command", "echo k", "--summary-extra-body", '{"chat_template_kwargs": {"thinking": false}}',
        "--summary-timeout", "15",
    ])
    assert args.summary_url == "http://127.0.0.1:8000/v1"
    assert args.summary_extra_body == {"chat_template_kwargs": {"thinking": False}}
    assert args.summary_timeout == 15.0



def test_questions_by_voice_are_off_by_default():
    args = parse_args([])
    assert args.voice_gateway_url is None
    assert args.voice_gateway_model is None


def test_voice_gateway_flags_parse():
    args = parse_args([
        "--voice-gateway-url", "ws://127.0.0.1:8007/ws/voice", "--voice-gateway-model", "m",
        "--voice-gateway-fallback-model", "f", "--voice-gateway-llm-options", '{"chat_template_kwargs": {"thinking": false}}',
        "--voice-gateway-first-token-timeout", "6",
    ])
    assert args.voice_gateway_url == "ws://127.0.0.1:8007/ws/voice"
    assert args.voice_gateway_llm_options == {"chat_template_kwargs": {"thinking": False}}
    assert args.voice_gateway_first_token_timeout == 6.0
    assert args.voice_gateway_language == "en"


def test_the_gateway_session_config_carries_model_options_and_fallback():
    from orca_talkback.__main__ import voice_gateway_config

    args = parse_args([
        "--voice-gateway-url", "ws://127.0.0.1:8007/ws/voice", "--voice-gateway-model", "m",
        "--voice-gateway-fallback-model", "f", "--voice-gateway-llm-options", '{"chat_template_kwargs": {"thinking": false}}',
    ])
    assert voice_gateway_config(args) == {
        "type": "config", "sample_rate": 16000, "streaming": True, "language": "en", "model": "m",
        "llm_options": {"chat_template_kwargs": {"thinking": False}},
        "fallback_model": "f", "llm_first_token_timeout": 8.0,
    }


def test_without_a_fallback_the_session_config_names_no_timeout():
    from orca_talkback.__main__ import voice_gateway_config

    args = parse_args(["--voice-gateway-url", "ws://127.0.0.1:8007/ws/voice", "--voice-gateway-model", "m"])
    assert "fallback_model" not in voice_gateway_config(args)
    assert "llm_first_token_timeout" not in voice_gateway_config(args)
