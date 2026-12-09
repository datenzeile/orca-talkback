"""Localhost HTTP endpoints the Orca plugin posts to, wired to the rules and the speaker."""

import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from orca_talkback.focus_memory import FocusMemory
from orca_talkback.rules import Action, FocusRules, Speak, Stop, is_agent_message
from orca_talkback.spoken import whole_reply_sentences

# How long after the hook reports your prompt the agent may start working and still count as prompted.
PROMPT_MATCH_SECONDS = 15
# A reply that finished while Orca was hidden plays when you come back, if you come back this soon.
HELD_REPLY_SECONDS = 600
# Said when a summary was asked for but none could be made, so the shortcut never just goes quiet.
NO_SUMMARY = "No summary right now."


def start_daemon_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="summary", daemon=True).start()


class VoiceDaemon:
    def __init__(
        self,
        rules: FocusRules,
        speaker: Any,
        lookup_message: Callable[[str], str],
        to_sentences: Callable[[str], Iterable[str]],
        log: Callable[[str], None] = print,
        verbose: bool = False,
        orca_visible_check: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        summarize: Callable[[str], Iterable[str]] | None = None,
        start_thread: Callable[[Callable[[], None]], None] = start_daemon_thread,
        focus_memory: FocusMemory | None = None,
        summary_by_default: bool = False,
        to_whole_sentences: Callable[[str], Iterable[str]] = whole_reply_sentences,
        conversation: Any = None,
    ) -> None:
        self._rules = rules
        self._clock = clock
        # The workspace on screen survives a restart, so replies speak before you next switch workspace.
        self._focus_memory = focus_memory
        self._focus_name: str | None = None
        restored = focus_memory.load() if focus_memory is not None else None
        if restored is not None:
            self._rules.on_focus(restored[0], now=clock())
            self._focus_name = restored[1]
            log(f"[focus] restored {restored[1]!r} from before the restart")
        # On-demand summaries: off unless a summarizer is configured. The pane whose reply was last
        # spoken or held is the one a summary is about.
        self._summarize = summarize
        self._start_thread = start_thread
        # With summaries by default, a finished reply is spoken as its summary; the whole reply on request.
        self._summary_by_default = summary_by_default and summarize is not None
        self._to_whole_sentences = to_whole_sentences
        # Questions by voice about the reply last spoken; off unless a conversation is configured.
        self._conversation = conversation
        self._last_reply_pane: str | None = None
        # The latest prompt the Claude Code hook reported for each session: when, and whether it was yours.
        self._prompts: dict[str, tuple[float, bool]] = {}
        # Each session's pane, and when each pane last woke up without a confirmed prompt from you,
        # so a report that arrives after the agent started working can still count.
        self._session_panes: dict[str, str] = {}
        self._unconfirmed_wakeups: dict[str, float] = {}
        # The reply that finished while Orca was hidden: its pane and when it finished.
        self._held_reply: tuple[str, float] | None = None
        self._verbose = verbose
        self._orca_visible_check = orca_visible_check
        # Voice mode: which workspaces the Talkback plugin muted, and each agent session's workspace ids.
        self._muted_workspace_ids: set[str] = set()
        self._off_everywhere = False
        self._session_workspace_ids: dict[str, set[str]] = {}
        self._speaker = speaker
        self._lookup_message = lookup_message
        self._to_sentences = to_sentences
        self._log = log
        self._lock = threading.Lock()
        # Wall-clock start time, reported by /health so a client can tell the daemon restarted.
        self.started_at = time.time()

    @property
    def is_playing(self) -> bool:
        return bool(self._speaker.is_playing)

    def handle_focus(self, payload: dict) -> None:
        context = payload.get("context") or {}
        if not isinstance(context, dict):
            raise ValueError("context must be an object")
        with self._lock:
            if self._verbose:
                self._log(f"[event] focus workspace={context.get('workspaceId')} name={context.get('displayName')!r}")
            action = self._rules.on_focus(context.get("workspaceId"), now=self._clock())
            if action is not None:
                self._log(f"[focus] {context.get('displayName')!r} -> {describe_action(action)}")
                self._focus_name = context.get("displayName")
                self.remember_focus()
            self._apply(action)

    def remember_focus(self) -> None:
        """Save the workspace on screen; called on every change and once more at shutdown."""
        if self._focus_memory is None:
            return
        try:
            self._focus_memory.save(self._rules.focused_workspace_id, self._focus_name)
        except OSError as error:
            self._log(f"[focus] could not remember the workspace: {error}")

    def handle_status(self, payload: dict) -> None:
        pane_key = payload.get("paneKey")
        state = payload.get("state")
        if not isinstance(pane_key, str) or not isinstance(state, str):
            raise ValueError("paneKey and state must be strings")
        with self._lock:
            session_id = payload.get("sessionId")
            if isinstance(session_id, str):
                self._session_workspace_ids[session_id] = {
                    workspace for workspace in (payload.get("workspaceId"), payload.get("workspaceListId"))
                    if isinstance(workspace, str)
                }
            if self._verbose:
                self._log(
                    f"[event] status pane={pane_key} state={state} session={payload.get('sessionId')} "
                    f"workspace={payload.get('workspaceId')} focused={self._rules.focused_workspace_id}"
                )
            if isinstance(session_id, str):
                self._session_panes[session_id] = pane_key
            user_prompted = self._user_prompted(session_id)
            if state == "working" and user_prompted is False:
                self._unconfirmed_wakeups.setdefault(pane_key, self._clock())
            elif state != "working":
                self._unconfirmed_wakeups.pop(pane_key, None)
            action = self._rules.on_status(
                payload.get("workspaceId"), pane_key, state, workspace_list_id=payload.get("workspaceListId"),
                user_prompted=user_prompted, now=self._clock(),
            )
            if action is not None:
                self._log(f"[status] {pane_key} {state} -> {describe_action(action)}")
            self._apply(action)

    def handle_prompt(self, payload: dict) -> None:
        """The Claude Code hook reports each prompt, so agent wake-ups are not mistaken for yours."""
        session_id = payload.get("session")
        prompt = payload.get("prompt", "")
        if not isinstance(session_id, str) or not isinstance(prompt, str):
            raise ValueError("session and prompt must be strings")
        from_you = not is_agent_message(prompt)
        with self._lock:
            self._prompts[session_id] = (self._clock(), from_you)
            if self._verbose:
                self._log(f"[prompt] session={session_id} from {'you' if from_you else 'another agent'}")
            pane_key = self._session_panes.get(session_id)
            woke_at = self._unconfirmed_wakeups.get(pane_key) if pane_key else None
            if from_you and woke_at is not None and self._clock() - woke_at <= PROMPT_MATCH_SECONDS:
                self._unconfirmed_wakeups.pop(pane_key, None)
                action = self._rules.mark_prompted(pane_key)
                if action is not None:
                    self._log(f"[prompt] {pane_key} -> {describe_action(action)} (reported after it started working)")
                self._apply(action)

    def _user_prompted(self, session_id: object) -> bool | None:
        """Whether your prompt just woke this session; None when the hook never reported on it."""
        if not isinstance(session_id, str) or session_id not in self._prompts:
            return None
        reported_at, from_you = self._prompts[session_id]
        return from_you and self._clock() - reported_at <= PROMPT_MATCH_SECONDS

    def handle_mutes(self, payload: dict) -> None:
        muted = payload.get("muted", [])
        off = payload.get("off", False)
        if not isinstance(muted, list) or not all(isinstance(item, str) for item in muted) or not isinstance(off, bool):
            raise ValueError("muted must be a list of strings and off a boolean")
        with self._lock:
            self._muted_workspace_ids = set(muted)
            self._off_everywhere = off

    def voice_mode(self, session_id: str) -> bool:
        """Whether an agent session should write a spoken line: Talkback on and its workspace not muted."""
        with self._lock:
            if self._off_everywhere:
                return False
            return not (self._session_workspace_ids.get(session_id, set()) & self._muted_workspace_ids)

    def handle_stop(self, payload: dict) -> None:
        self._log("[stop] requested")
        with self._lock:
            self._held_reply = None
        self._speaker.stop("requested")

    def enforce_orca_visible(self) -> None:
        """Called twice a second: stop playback once Orca is hidden, and play a held reply once it is back."""
        if self._orca_visible_check is None:
            return
        with self._lock:
            held_reply = self._held_reply
        if held_reply is None and not self._speaker.is_playing:
            return
        visible = self._orca_visible_check()
        if self._speaker.is_playing and not visible:
            self._speaker.stop("no Orca window is visible")
        if held_reply is None or not visible:
            return
        with self._lock:
            if self._held_reply != held_reply:
                return  # replaced or dropped while the check ran
            self._held_reply = None
            pane_key, finished_at = held_reply
            if self._clock() - finished_at > HELD_REPLY_SECONDS:
                self._log(f"[speak] dropped the held reply from {pane_key}: you were away too long")
                return
            self._log("[speak] Orca is visible again, playing the held reply")
            self._speak(pane_key)

    def _apply(self, action: Action | None) -> None:
        if action is not None:
            # You moved on (another workspace, a new prompt, the agent working again), or a newer
            # reply is about to play, so a held reply is stale, and so is a spoken conversation about it.
            self._held_reply = None
            if self._conversation is not None:
                self._conversation.reset()
        if isinstance(action, Stop):
            self._speaker.stop(action.reason)
        elif isinstance(action, Speak):
            if self._orca_visible_check is not None and not self._orca_visible_check():
                self._held_reply = (action.pane_key, self._clock())
                self._last_reply_pane = action.pane_key
                self._log("[speak] holding the reply until Orca is visible")
                return
            self._speak(action.pane_key)

    def _speak(self, pane_key: str) -> None:
        message = self._lookup_message(pane_key)
        if not message.strip():
            self._log(f"[speak] no message for {pane_key}")
            return
        self._last_reply_pane = pane_key
        if self._summary_by_default:
            self._log(f"[speak] summary of the reply from {pane_key}")
            self._speaker.speak(self._logged(self._summary_or(message, lambda: self._to_sentences(message))))
            return
        self._log(f"[speak] reply from {pane_key}")
        self._speaker.speak(self._logged(self._to_sentences(message)))

    def handle_summarize(self, payload: dict) -> dict:
        """Speak a short summary of the reply last spoken or held, instead of the reply itself.

        Answers at once and does the work on another thread: reading the reply and asking the model
        take seconds, and the caller (a palette command or shortcut) should not wait for them.
        """
        with self._lock:
            if self._summarize is None:
                return {"ok": False, "reason": "summaries are off"}
            pane_key = self._last_reply_pane
            if pane_key is None:
                return {"ok": False, "reason": "nothing to summarize yet"}
            self._held_reply = None  # the summary replaces a reply still waiting to be played
        self._speaker.stop("summary requested")
        self._start_thread(lambda: self._speak_summary(pane_key))
        return {"ok": True}

    def _speak_summary(self, pane_key: str) -> None:
        message = self._lookup_message(pane_key)
        if not message.strip():
            self._log(f"[summary] no message for {pane_key}")
            return
        self._log(f"[summary] {pane_key}")
        self._speaker.speak(self._logged(self._summary_or(message, lambda: [NO_SUMMARY])))

    def _summary_or(self, message: str, fallback: Callable[[], Iterable[str]]) -> Iterable[str]:
        """The summary's sentences; if it fails before saying anything, the fallback instead of silence."""
        said_something = False
        try:
            for sentence in self._summarize(message):
                said_something = True
                yield sentence
        except Exception as error:
            self._log(f"[summary] failed: {error}")
            if not said_something:
                yield from fallback()

    def handle_ask(self, payload: dict) -> dict:
        """Listen for a spoken question about the reply last spoken or held, and play the voice agent's answer."""
        with self._lock:
            if self._conversation is None:
                return {"ok": False, "reason": "questions are off"}
            pane_key = self._last_reply_pane
            if pane_key is None:
                return {"ok": False, "reason": "nothing to ask about yet"}
            if self._conversation.busy:
                return {"ok": False, "reason": "already listening"}
            self._held_reply = None
        self._speaker.stop("question")
        self._start_thread(lambda: self._ask(pane_key))
        return {"ok": True}

    def _ask(self, pane_key: str) -> None:
        message = self._lookup_message(pane_key)
        self._log(f"[ask] about the reply from {pane_key}")
        self._conversation.ask(pane_key, message)

    def handle_read_whole(self, payload: dict) -> dict:
        """Read the whole reply last spoken or held, past the usual cut and instead of any summary."""
        with self._lock:
            pane_key = self._last_reply_pane
            if pane_key is None:
                return {"ok": False, "reason": "nothing to read yet"}
            self._held_reply = None
        self._speaker.stop("whole reply requested")
        self._start_thread(lambda: self._speak_whole(pane_key))
        return {"ok": True}

    def _speak_whole(self, pane_key: str) -> None:
        message = self._lookup_message(pane_key)
        if not message.strip():
            self._log(f"[speak] no message for {pane_key}")
            return
        self._log(f"[speak] the whole reply from {pane_key}")
        self._speaker.speak(self._logged(self._to_whole_sentences(message)))

    def _logged(self, sentences: Iterable[str]) -> Iterable[str]:
        for sentence in sentences:
            self._log(f"[say] {sentence}")
            yield sentence


def describe_action(action: Action) -> str:
    if isinstance(action, Stop):
        return f"stop ({action.reason})"
    return "speak"


MAX_BODY_BYTES = 1_000_000


class TalkbackServer(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        # Why: a reply that starts speaking can take the caller longer to answer than it waits (the plugin
        # gives up after 3 s); the request was handled, so a client that left is not an error.
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def make_server(
    daemon: VoiceDaemon,
    host: str = "127.0.0.1",
    port: int = 47823,
    log: Callable[[str], None] = print,
) -> ThreadingHTTPServer:
    routes: dict[str, Callable[[dict], dict | None]] = {
        "/focus": daemon.handle_focus,
        "/status": daemon.handle_status,
        "/stop": daemon.handle_stop,
        "/mutes": daemon.handle_mutes,
        "/prompt": daemon.handle_prompt,
        "/summarize": daemon.handle_summarize,
        "/read-whole": daemon.handle_read_whole,
        "/ask": daemon.handle_ask,
    }

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/health":
                self._respond(200, {"ok": True, "playing": daemon.is_playing, "startedAt": daemon.started_at})
            elif url.path == "/voice-mode":
                session_id = parse_qs(url.query).get("session", [""])[0]
                self._respond(200, {"voice": daemon.voice_mode(session_id)})
            else:
                self._respond(404, {"error": "not found"})

        def do_POST(self) -> None:
            route = routes.get(self.path)
            if route is None:
                self._respond(404, {"error": "not found"})
                return
            content_type = self.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type != "application/json":
                self._respond(415, {"error": "content-type must be application/json"})
                return
            try:
                length = int(self.headers.get("content-length", "0"))
                if length < 0 or length > MAX_BODY_BYTES:
                    raise ValueError("invalid content-length")
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
                result = route(payload)
            except ValueError as error:  # includes json.JSONDecodeError
                self._respond(400, {"error": str(error)})
                return
            except Exception as error:
                log(f"[error] {self.path}: {error!r}")
                self._respond(500, {"error": "internal error"})
                return
            self._respond(200, result if isinstance(result, dict) else {"ok": True})

        def _respond(self, status: int, body: dict) -> None:
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return TalkbackServer((host, port), Handler)
