# ABOUTME: Tests for remembering the focused workspace across daemon restarts: saving, loading, expiry,
# ABOUTME: and the daemon speaking a reply in the remembered workspace before any new focus event arrives.
import json

from orca_talkback.focus_memory import RESTORE_SECONDS, FocusMemory
from orca_talkback.rules import FocusRules
from orca_talkback.server import VoiceDaemon

WORKSPACE = "repo-1::/home/me/project"


class FakeSpeaker:
    def __init__(self):
        self.spoken: list[list[str]] = []
        self.is_playing = False

    def speak(self, sentences):
        self.spoken.append(list(sentences))

    def stop(self, reason):
        pass


def memory(tmp_path, now: list[float]) -> FocusMemory:
    return FocusMemory(tmp_path / "focus.json", clock=lambda: now[0])


def test_a_saved_focus_is_loaded_back(tmp_path):
    now = [1000.0]
    memory(tmp_path, now).save(WORKSPACE, "project")
    assert memory(tmp_path, now).load() == (WORKSPACE, "project")


def test_nothing_is_loaded_without_a_saved_focus(tmp_path):
    assert memory(tmp_path, [1000.0]).load() is None


def test_an_unreadable_file_is_ignored(tmp_path):
    (tmp_path / "focus.json").write_text("{broken")
    assert memory(tmp_path, [1000.0]).load() is None


def test_a_focus_older_than_the_restore_window_is_forgotten(tmp_path):
    now = [1000.0]
    memory(tmp_path, now).save(WORKSPACE, "project")
    now[0] += RESTORE_SECONDS + 1
    assert memory(tmp_path, now).load() is None


def test_no_workspace_on_screen_is_remembered_as_none(tmp_path):
    now = [1000.0]
    memory(tmp_path, now).save(None, None)
    assert memory(tmp_path, now).load() is None


def test_saving_creates_the_folder_and_writes_json(tmp_path):
    now = [1000.0]
    FocusMemory(tmp_path / "cache" / "focus.json", clock=lambda: now[0]).save(WORKSPACE, "project")
    stored = json.loads((tmp_path / "cache" / "focus.json").read_text())
    assert stored == {"workspaceId": WORKSPACE, "displayName": "project", "savedAt": 1000.0}


def make_daemon(focus_memory: FocusMemory, messages: dict[str, str]):
    speaker = FakeSpeaker()
    log_lines: list[str] = []
    daemon = VoiceDaemon(
        FocusRules(), speaker,
        lookup_message=lambda pane_key: messages.get(pane_key, ""),
        to_sentences=lambda reply: [reply],
        log=log_lines.append,
        focus_memory=focus_memory,
    )
    return daemon, speaker, log_lines


def status(pane_key: str, state: str) -> dict:
    return {"workspaceId": WORKSPACE, "paneKey": pane_key, "state": state, "receivedAt": 1}


def test_a_restarted_daemon_speaks_in_the_workspace_you_were_looking_at(tmp_path):
    now = [1000.0]
    memory(tmp_path, now).save(WORKSPACE, "project")
    now[0] += 30  # the restart
    daemon, speaker, log_lines = make_daemon(memory(tmp_path, now), {"pane-a": "All tests pass."})
    daemon.handle_status(status("pane-a", "working"))
    daemon.handle_status(status("pane-a", "done"))
    assert speaker.spoken == [["All tests pass."]]
    assert "[focus] restored 'project' from before the restart" in log_lines


def test_focus_changes_are_remembered_and_refreshed_at_shutdown(tmp_path):
    now = [1000.0]
    daemon, _, _ = make_daemon(memory(tmp_path, now), {})
    daemon.handle_focus({"context": {"workspaceId": WORKSPACE, "displayName": "project"}})
    assert memory(tmp_path, now).load() == (WORKSPACE, "project")
    now[0] += RESTORE_SECONDS  # an hour in the same workspace would otherwise let it expire
    daemon.remember_focus()
    now[0] += 30
    assert memory(tmp_path, now).load() == (WORKSPACE, "project")
