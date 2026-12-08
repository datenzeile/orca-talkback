# ABOUTME: On-demand spoken summaries: asks an OpenAI-compatible chat endpoint for a short spoken version of
# ABOUTME: a reply and streams it back sentence by sentence. Used only when summary flags are configured.
"""Summarise a written agent reply into one to three spoken sentences.

Opt-in: nothing here runs unless the daemon is started with a summary endpoint and model. The endpoint
can be any OpenAI-compatible server (a local model server or a gateway in front of one).
"""

import json
import shlex
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator

from orca_talkback.spoken import (
    SentenceChunker,
    extract_spoken_line,
    split_sentences,
    strip_for_speech,
)

# How much of the cleaned-up reply is sent; long replies are cut at a sentence boundary.
SUMMARY_INPUT_CHARS = 12_000
SUMMARY_MAX_TOKENS = 200
KEY_COMMAND_TIMEOUT_SECONDS = 10
SYSTEM_PROMPT = (
    "You turn a coding agent's written reply into what it would say out loud to a colleague. "
    "Answer with one to three short conversational sentences: what was done or found, and any question "
    "for the user. Make the first sentence short. No markdown, code, file paths, URLs or lists."
)
# Why: without thinking, a model tends to answer a bare reply as if it were a question to it, so the reply
# is quoted and the task restated after it.
SPEAK_AS_AGENT = (
    "Say this reply out loud as the agent who wrote it, in one to three short sentences. "
    "Retell it; do not answer it or comment on it."
)


class SummaryError(Exception):
    """The summary could not be fetched; the message never contains the key."""


def endpoint_url(value: str) -> str:
    """The endpoint without a trailing slash; anything but http(s) is refused, so urllib never reads files."""
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"not an http address: {value!r}")
    return value.rstrip("/")


def summary_request(reply: str, model: str, extra_body: dict | None = None) -> dict:
    """The chat completion request; `extra_body` adds endpoint-specific fields, such as turning thinking off."""
    request = {
        "model": model,
        "stream": True,
        "max_tokens": SUMMARY_MAX_TOKENS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"<reply>\n{reply}\n</reply>\n\n{SPEAK_AS_AGENT}"},
        ],
    }
    request.update(extra_body or {})
    return request


def stream_summary(url: str, key: str, request: dict, timeout: float) -> Iterator[str]:
    """Yield the answer's text as it streams in; the model's reasoning, if it sends any, is skipped."""
    headers = {"content-type": "application/json", "accept": "text/event-stream"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    http_request = urllib.request.Request(
        f"{endpoint_url(url)}/chat/completions", data=json.dumps(request).encode(), headers=headers, method="POST",
    )
    try:
        # endpoint_url allows only http(s), so a configured URL cannot make urllib read local files.
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        response = urllib.request.urlopen(http_request, timeout=timeout)
    except urllib.error.HTTPError as error:
        raise SummaryError(f"the endpoint answered HTTP {error.code}") from None
    except OSError as error:
        raise SummaryError(f"the endpoint could not be reached: {error}") from None
    with response:
        try:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    return
                yield from _content_pieces(data)
        except OSError as error:
            raise SummaryError(f"the endpoint stopped answering: {error}") from None


def _content_pieces(data: str) -> Iterator[str]:
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return
    if not isinstance(chunk, dict):
        return
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        content = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(content, str) and content:
            yield content


def read_key(command: str) -> str:
    """Run the key command (no shell) and return what it prints, so the key stays out of flags and logs."""
    try:
        completed = subprocess.run(
            shlex.split(command), capture_output=True, text=True, timeout=KEY_COMMAND_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SummaryError(f"the key command could not run: {type(error).__name__}") from None
    key = completed.stdout.strip()
    if completed.returncode != 0 or not key:
        raise SummaryError(f"the key command gave no key (exit {completed.returncode})")
    return key


def summary_sentences(
    reply: str,
    url: str,
    model: str,
    key_command: str | None = None,
    extra_body: dict | None = None,
    timeout: float = 20.0,
) -> Iterator[str]:
    """What to say for a summary: the agent's own spoken line if it wrote one, else the model's summary."""
    spoken_line = extract_spoken_line(reply)
    if spoken_line is not None:
        yield from split_sentences(spoken_line)
        return
    key = read_key(key_command) if key_command else ""
    request = summary_request(strip_for_speech(reply, max_chars=SUMMARY_INPUT_CHARS), model, extra_body)
    chunker = SentenceChunker()
    for piece in stream_summary(url, key, request, timeout):
        yield from chunker.feed(piece)
    yield from chunker.flush()
