# ABOUTME: Remembers which Orca workspace is on screen across daemon restarts, in a small JSON file, so a
# ABOUTME: restarted daemon speaks at once instead of waiting until you next switch workspace.
"""The focused workspace, kept on disk for a short while.

Orca's plugin only reports focus when it changes, so a daemon that restarts (an upgrade, a crash, a
launch agent reload) would otherwise treat every reply as off screen until you next pick a workspace.
A remembered focus is trusted only for RESTORE_SECONDS: after a reboot or a long pause it is stale.
"""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

RESTORE_SECONDS = 600


class FocusMemory:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time, max_age: float = RESTORE_SECONDS) -> None:
        self._path = path
        self._clock = clock
        self._max_age = max_age

    def load(self) -> tuple[str, str | None] | None:
        """The remembered workspace id and name, or None when there is none, or it is unreadable or stale."""
        try:
            stored = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict):
            return None
        workspace_id, saved_at = stored.get("workspaceId"), stored.get("savedAt")
        if not isinstance(workspace_id, str) or not isinstance(saved_at, (int, float)):
            return None
        if self._clock() - saved_at > self._max_age:
            return None
        display_name = stored.get("displayName")
        return workspace_id, display_name if isinstance(display_name, str) else None

    def save(self, workspace_id: str | None, display_name: str | None) -> None:
        """Write the focus atomically, so a crash mid-write never leaves a half file behind."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"workspaceId": workspace_id, "displayName": display_name, "savedAt": self._clock()}))
        os.replace(temporary, self._path)
