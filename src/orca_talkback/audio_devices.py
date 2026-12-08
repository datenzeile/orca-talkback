# ABOUTME: Reads the ids of macOS's default speaker and microphone from CoreAudio (no permissions needed), so
# ABOUTME: the speaker can notice a device change and reread PortAudio's device list only then.
"""Which audio devices macOS uses by default right now.

PortAudio reads the device list once, so after you plug in a USB interface or pick another speaker it
keeps playing to the old default. Rereading the list after every reply leaks audio resources, so the
speaker compares these ids before each reply and rereads only when they changed.
"""

import ctypes
import ctypes.util
import functools
import sys

SYSTEM_OBJECT = 1
DEFAULT_OUTPUT_DEVICE = 0x644F7574  # 'dOut'
DEFAULT_INPUT_DEVICE = 0x64496E20  # 'dIn '
HARDWARE_RUN_LOOP = 0x726E6C70  # 'rnlp'
SCOPE_GLOBAL = 0x676C6F62  # 'glob'
ELEMENT_MAIN = 0


class PropertyAddress(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


@functools.cache
def _core_audio() -> ctypes.CDLL | None:
    if sys.platform != "darwin":
        return None
    path = ctypes.util.find_library("CoreAudio")
    if not path:
        return None
    core_audio = ctypes.CDLL(path)
    core_audio.AudioObjectGetPropertyData.restype = ctypes.c_int32
    core_audio.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(PropertyAddress), ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    core_audio.AudioObjectSetPropertyData.restype = ctypes.c_int32
    core_audio.AudioObjectSetPropertyData.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(PropertyAddress), ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
    ]
    # Why: the daemon has no run loop, so CoreAudio must handle device changes on its own thread,
    # or the default device it reports never changes.
    no_run_loop = ctypes.c_void_p(None)
    core_audio.AudioObjectSetPropertyData(
        SYSTEM_OBJECT, ctypes.byref(PropertyAddress(HARDWARE_RUN_LOOP, SCOPE_GLOBAL, ELEMENT_MAIN)),
        0, None, ctypes.sizeof(no_run_loop), ctypes.byref(no_run_loop),
    )
    return core_audio


def _default_device(core_audio: ctypes.CDLL, selector: int) -> int | None:
    device = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(device))
    status = core_audio.AudioObjectGetPropertyData(
        SYSTEM_OBJECT, ctypes.byref(PropertyAddress(selector, SCOPE_GLOBAL, ELEMENT_MAIN)),
        0, None, ctypes.byref(size), ctypes.byref(device),
    )
    return device.value if status == 0 else None


def default_device_ids() -> tuple[int | None, int | None] | None:
    """The default output and input device ids, or None where CoreAudio is not available."""
    try:
        core_audio = _core_audio()
    except OSError:
        return None
    if core_audio is None:
        return None
    return _default_device(core_audio, DEFAULT_OUTPUT_DEVICE), _default_device(core_audio, DEFAULT_INPUT_DEVICE)
