# ABOUTME: Tests for reading macOS's default speaker and microphone ids from CoreAudio, which the speaker
# ABOUTME: compares before each reply to notice a device change; runs on macOS only.
import sys

import pytest

from orca_talkback.audio_devices import default_device_ids

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="CoreAudio exists on macOS only")


def test_the_default_output_device_has_an_id():
    output_id, _ = default_device_ids()
    assert isinstance(output_id, int) and output_id > 0


def test_reading_twice_without_a_change_gives_the_same_ids():
    assert default_device_ids() == default_device_ids()
