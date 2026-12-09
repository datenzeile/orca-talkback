"""Run the orca-talkback daemon: uv run python -m orca_talkback"""

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from functools import partial
from pathlib import Path

from orca_talkback.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    BargeInDetector,
    make_aec_processor,
    make_speech_probability,
)
from orca_talkback.audio_devices import default_device_ids
from orca_talkback.conversation import Conversation
from orca_talkback.focus_memory import FocusMemory
from orca_talkback.gateway import GatewaySession, ws_url
from orca_talkback.replies import last_assistant_message, recent_conversation
from orca_talkback.rules import FocusRules
from orca_talkback.server import VoiceDaemon, make_server
from orca_talkback.speaker import (
    Speaker,
    default_input_name,
    first_real_input,
    looks_virtual,
    open_named_input,
    open_sounddevice_input,
    open_sounddevice_output,
    refresh_sounddevice_devices,
    resolve_input_device,
)
from orca_talkback.spoken import spoken_sentences
from orca_talkback.summary import endpoint_url, summary_sentences
from orca_talkback.visibility import orca_is_visible

KOKORO_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"


def log(line: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)


def raise_keyboard_interrupt(signal_number: int, frame: object) -> None:
    raise KeyboardInterrupt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="orca-talkback", description="Hear your Orca coding agents talk back.",
        epilog="Run `orca-talkback setup` once first to install the Claude Code hook and the voice.",
    )
    parser.add_argument("--port", type=int, default=47823)
    parser.add_argument("--speak-when-hidden", action="store_true",
                        help="also speak when no Orca window is visible (default: only while you are looking at Orca)")
    parser.add_argument("--verbose", action="store_true",
                        help="log every Orca event the plugin forwards, for troubleshooting")
    parser.add_argument("--voice", default="bf_emma", help="Kokoro voice")
    parser.add_argument("--speed", type=float, default=1.1)
    parser.add_argument("--barge-in", action=argparse.BooleanOptionalAction, default=True,
                        help="stop speaking when you talk over it")
    parser.add_argument("--barge-in-ms", type=int, default=160,
                        help="continuous speech needed to interrupt")
    parser.add_argument("--vad-threshold", type=float, default=0.8)
    parser.add_argument("--input-device", default=None,
                        help="microphone for barge-in, matched by name (default: the system input)")
    summaries = parser.add_argument_group(
        "summaries on demand", "POST /summarize speaks a short summary of the last reply. Off unless "
                               "--summary-url and --summary-model are set (any OpenAI-compatible endpoint).",
    )
    summaries.add_argument("--summary-url", type=endpoint_url, default=None,
                           help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    summaries.add_argument("--summary-model", default=None, help="model name the endpoint expects")
    summaries.add_argument("--summary-key-command", default=None,
                           help="command that prints the API key (run without a shell; keeps the key out of flags)")
    summaries.add_argument("--summary-extra-body", type=json.loads, default=None,
                           help='JSON merged into the request, e.g. \'{"chat_template_kwargs": {"thinking": false}}\'')
    summaries.add_argument("--summary-timeout", type=float, default=20.0,
                           help="seconds to wait for the endpoint before giving up")
    summaries.add_argument("--summary-by-default", action="store_true",
                           help="speak each finished reply as its summary; POST /read-whole reads the whole reply")
    questions = parser.add_argument_group(
        "questions by voice", "POST /ask listens for a spoken question about the last reply and plays a voice "
                              "gateway's answer. Off unless --voice-gateway-url and --voice-gateway-model are set.",
    )
    questions.add_argument("--voice-gateway-url", type=ws_url, default=None,
                           help="streaming voice gateway, e.g. ws://127.0.0.1:8007/ws/voice")
    questions.add_argument("--voice-gateway-model", default=None, help="model the gateway answers with")
    questions.add_argument("--voice-gateway-fallback-model", default=None,
                           help="model the gateway switches to when the first one gives no answer in time")
    questions.add_argument("--voice-gateway-llm-options", type=json.loads, default=None,
                           help='JSON the gateway adds to its model request, e.g. \'{"chat_template_kwargs": {"thinking": false}}\'')
    questions.add_argument("--voice-gateway-first-token-timeout", type=float, default=8.0,
                           help="seconds the gateway waits for the first model's first words before the fallback")
    questions.add_argument("--voice-gateway-language", default="en", help="language of questions and answers")
    return parser.parse_args(argv)


def voice_gateway_config(args: argparse.Namespace) -> dict:
    """The session config the gateway gets once per conversation, before the system prompt is added."""
    config = {
        "type": "config", "sample_rate": SAMPLE_RATE, "streaming": True,
        "language": args.voice_gateway_language, "model": args.voice_gateway_model,
    }
    if args.voice_gateway_llm_options:
        config["llm_options"] = args.voice_gateway_llm_options
    if args.voice_gateway_fallback_model:
        config["fallback_model"] = args.voice_gateway_fallback_model
        config["llm_first_token_timeout"] = args.voice_gateway_first_token_timeout
    return config


def kokoro_language(voice: str) -> str:
    return "en-gb" if voice.startswith("b") else "en-us"


def model_cache_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "orca-talkback"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "orca-talkback"


VISIBILITY_CHECK_SECONDS = 0.5


def start_visibility_watch(daemon: VoiceDaemon) -> None:
    """Stop playback soon after Orca is covered, minimised or hidden."""
    def watch() -> None:
        while True:
            time.sleep(VISIBILITY_CHECK_SECONDS)
            try:
                daemon.enforce_orca_visible()
            except Exception as error:  # never let the watcher die
                log(f"[speak] visibility check failed: {error!r}")

    threading.Thread(target=watch, name="visibility-watch", daemon=True).start()


def choose_microphone(requested_name: str | None):
    """Pick the barge-in mic and say which one, since a virtual default input silently breaks barge-in."""
    if requested_name:
        _, device_name = resolve_input_device(requested_name)
        log(f"[audio] barge-in microphone: {device_name}")
        return partial(open_named_input, name=device_name)
    device_name = default_input_name()
    if not looks_virtual(device_name):
        log(f"[audio] barge-in microphone: {device_name} (system default)")
        return open_sounddevice_input
    real_input = first_real_input()
    if real_input is None:
        log(f"[audio] warning: the only microphones are virtual ({device_name!r}), so barge-in may never hear you")
        return open_sounddevice_input
    _, real_name = real_input
    log(f"[audio] barge-in microphone: {real_name} (the system default, {device_name!r}, is a virtual device)")
    return partial(open_named_input, name=real_name)


def load_kokoro():
    from kokoro_onnx import Kokoro

    cache_dir = model_cache_dir()
    model_file = cache_dir / "kokoro-v1.0.onnx"
    voices_file = cache_dir / "voices-v1.0.bin"
    if not model_file.exists() or not voices_file.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Downloading Kokoro model (~340MB) to {cache_dir}...", flush=True)
        for target in (model_file, voices_file):
            partial = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(f"{KOKORO_BASE_URL}/{target.name}", partial)
            partial.replace(target)  # only complete files ever get the real name
    return Kokoro(str(model_file), str(voices_file))


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["setup"]:
        from orca_talkback.setup_command import run_setup

        run_setup()
        return
    args = parse_args(arguments)
    print("Loading Kokoro TTS...", flush=True)
    kokoro = load_kokoro()

    def synthesize(text: str):
        return kokoro.create(text, voice=args.voice, speed=args.speed, lang=kokoro_language(args.voice))

    detector_factory = None
    if args.barge_in:
        print("Loading Silero VAD and WebRTC AEC3...", flush=True)
        speech_probability, reset_vad = make_speech_probability()
        required_chunks = max(1, math.ceil(args.barge_in_ms / (CHUNK_SAMPLES / SAMPLE_RATE * 1000)))

        def new_detector() -> BargeInDetector:
            return BargeInDetector(
                make_aec_processor(), speech_probability, reset_vad,
                required_chunks=required_chunks, threshold=args.vad_threshold,
            )

        detector_factory = new_detector

    asks_questions = bool(args.voice_gateway_url and args.voice_gateway_model)
    microphone = choose_microphone(args.input_device) if args.barge_in or asks_questions else None
    speaker = Speaker(
        synthesize, open_sounddevice_output,
        open_input=microphone if args.barge_in else None,
        make_detector=detector_factory, refresh_devices=refresh_sounddevice_devices, log=log,
        default_devices=default_device_ids,
    )
    summarize = None
    if args.summary_url and args.summary_model:
        summarize = partial(
            summary_sentences, url=args.summary_url, model=args.summary_model,
            key_command=args.summary_key_command, extra_body=args.summary_extra_body,
            timeout=args.summary_timeout,
        )
        log(f"[summary] on demand via {args.summary_url} ({args.summary_model})")
    conversation = None
    if asks_questions:
        config = voice_gateway_config(args)
        conversation = Conversation(
            new_session=lambda prompt: GatewaySession(args.voice_gateway_url, {**config, "system_prompt": prompt}, log=log),
            recent_conversation=recent_conversation,
            open_input=microphone,
            play=speaker.play_audio,
            say=speaker.speak,
            log=log,
        )
        log(f"[ask] questions by voice via {args.voice_gateway_url} ({args.voice_gateway_model})")
    daemon = VoiceDaemon(
        FocusRules(), speaker, last_assistant_message,
        spoken_sentences,
        log=log, verbose=args.verbose,
        orca_visible_check=None if args.speak_when_hidden else orca_is_visible,
        summarize=summarize,
        focus_memory=FocusMemory(model_cache_dir() / "focus.json"),
        summary_by_default=args.summary_by_default,
        conversation=conversation,
    )
    if not args.speak_when_hidden:
        log("[speak] only while an Orca window is visible on a screen (--speak-when-hidden to change)")
        start_visibility_watch(daemon)
    server = make_server(daemon, port=args.port, log=log)
    print(f"orca-talkback listening on http://127.0.0.1:{args.port} (Ctrl+C to quit)", flush=True)
    signal.signal(signal.SIGTERM, raise_keyboard_interrupt)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        speaker.stop("shutting down")
        daemon.remember_focus()
        server.server_close()


if __name__ == "__main__":
    main()
