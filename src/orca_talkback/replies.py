"""Read an Orca pane's last assistant message through the Orca CLI."""

import json
import os
import shutil
import subprocess
from collections.abc import Callable

ORCA_APP_CLI = "/Applications/Orca.app/Contents/Resources/bin/orca"


def orca_cli_path() -> str:
    return os.environ.get("ORCA_CLI_COMMAND") or shutil.which("orca") or ORCA_APP_CLI


def full_assistant_text(
    orca_session_id: str,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
    """Return the newest assistant message text for a session, or "" if unavailable."""
    try:
        completed = run(
            [orca_cli_path(), "agent", "read", orca_session_id, "--json", "--limit", "20"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    try:
        entries = json.loads(completed.stdout)["result"]["entries"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return ""
    if not isinstance(entries, list):
        return ""
    for entry in reversed(entries):
        if (
            isinstance(entry, dict)
            and entry.get("kind") == "message"
            and entry.get("role") == "assistant"
            and isinstance(entry.get("text"), str)
            and entry["text"]
        ):
            return entry["text"]
    return ""


def _listed_agent(
    pane_key: str,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> dict | None:
    """The pane's entry in `orca agent list`, or None when Orca does not list it."""
    try:
        completed = run(
            [orca_cli_path(), "agent", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        agents = json.loads(completed.stdout)["result"]["agents"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(agents, list):
        return None
    for agent in agents:
        if isinstance(agent, dict) and agent.get("paneKey") == pane_key:
            return agent
    return None


def last_assistant_message(
    pane_key: str,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    """Return the pane's last assistant message, or "" if Orca does not list it."""
    agent = _listed_agent(pane_key, run)
    if agent is None:
        return ""
    orca_session_id = agent.get("orcaSessionId")
    if isinstance(orca_session_id, str):
        full_text = full_assistant_text(orca_session_id, run)
        if full_text:
            return full_text
    message = agent.get("lastAssistantMessage")
    return message if isinstance(message, str) else ""


# How much of the agent's conversation a spoken question gets as context; the newest part is kept.
CONVERSATION_CHARS = 12_000


def recent_conversation(
    pane_key: str,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    max_chars: int = CONVERSATION_CHARS,
) -> str:
    """The pane's recent conversation as plain lines (your prompts, its replies, the tools it used), or ""."""
    agent = _listed_agent(pane_key, run)
    orca_session_id = agent.get("orcaSessionId") if agent else None
    if not isinstance(orca_session_id, str):
        return ""
    try:
        completed = run(
            [orca_cli_path(), "agent", "read", orca_session_id, "--json", "--limit", "100"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        entries = json.loads(completed.stdout)["result"]["entries"]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError, TypeError):
        return ""
    lines = [line for entry in entries if isinstance(entry, dict) for line in _told(entry)]
    told = "\n".join(lines)
    if len(told) <= max_chars:
        return told
    cut = told[-max_chars:]
    return cut[cut.index("\n") + 1:] if "\n" in cut else cut


def _told(entry: dict) -> list[str]:
    if entry.get("kind") != "message":
        return []
    text = entry.get("text") if isinstance(entry.get("text"), str) else ""
    if entry.get("role") == "user":
        return [f"You: {text.strip()}"] if text.strip() else []
    if entry.get("role") != "assistant":
        return []
    if text.strip():
        return [f"Agent: {text.strip()}"]
    tools = [tool for tool in entry.get("tools") or [] if isinstance(tool, str)]
    return [f"Agent used: {', '.join(tools)}"] if tools else []
