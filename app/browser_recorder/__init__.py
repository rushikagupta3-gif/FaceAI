"""Webcam recording in the visitor's browser, for when the app is hosted.

The browser sends the recording as JPEG frames. They are written to a temporary
folder, which the pipeline already reads like any other frame folder.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import streamlit.components.v1 as components

MAX_FRAMES = 2400
MAX_BYTES = 150 * 1024 * 1024
MIN_FPS, MAX_FPS = 5.0, 75.0

_component = components.declare_component("browser_recorder", path=str(Path(__file__).parent))


def browser_recorder() -> dict | None:
    """Show the recorder; returns the latest recording sent by the browser, if any."""
    return _component(key="browser_recorder", default=None)


def save_frames(recording: dict, folder: Path) -> float:
    """Write the recording's JPEG frames into ``folder`` and return its frame rate.

    The payload comes from a browser, so it is validated; raises ValueError if it is bad.
    """
    try:
        fps = float(recording["fps"])
        sizes = [int(n) for n in recording["sizes"]]
        data = base64.b64decode(recording["data"], validate=True)
    except (KeyError, TypeError, binascii.Error) as exc:
        raise ValueError("the recording did not arrive intact") from exc
    if not MIN_FPS <= fps <= MAX_FPS:
        raise ValueError(f"unusable frame rate ({fps:.1f} fps); close other apps and try again")
    if not 2 <= len(sizes) <= MAX_FRAMES or len(data) > MAX_BYTES:
        raise ValueError("the recording is empty or too large")
    if min(sizes) <= 0 or sum(sizes) != len(data):
        raise ValueError("the recording did not arrive intact")

    folder.mkdir(parents=True, exist_ok=True)
    offset = 0
    for index, size in enumerate(sizes):
        frame = data[offset : offset + size]
        if not frame.startswith(b"\xff\xd8"):
            raise ValueError("the recording contains a frame that is not a JPEG")
        (folder / f"frame_{index:05d}.jpg").write_bytes(frame)
        offset += size
    return fps
