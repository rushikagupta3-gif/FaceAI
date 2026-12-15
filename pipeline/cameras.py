"""Find the computer's own webcam by name.

On a Mac, an iPhone near the computer can become the default camera on its own
(Continuity Camera), so "camera 0" may be the phone. This module lists the cameras
with their names, in the same order OpenCV numbers them, so the scanner can pick the
built-in webcam.

The names come from Apple's AVFoundation (``pyobjc-framework-AVFoundation``, installed
on macOS only). On other systems, or without it, ``list_cameras`` returns an empty list
and the scanner falls back to camera numbers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

PHONE_WORDS = ("iphone", "ipad", "continuity", "desk view")
BUILT_IN_WORDS = ("facetime", "macbook", "built-in", "imac")


@dataclass(frozen=True)
class Camera:
    index: int  # the number OpenCV opens it with
    name: str
    built_in: bool
    phone: bool


def classify(name: str, device_type: str = "") -> tuple[bool, bool]:
    """``(built_in, phone)`` for a camera, from its name and AVFoundation device type."""
    text = f"{name} {device_type}".lower()
    phone = any(word in text for word in PHONE_WORDS)
    built_in = not phone and (any(word in text for word in BUILT_IN_WORDS) or "builtin" in text)
    return built_in, phone


def list_cameras() -> list[Camera]:
    """The cameras OpenCV can open, by name. Empty if names are not available."""
    if sys.platform != "darwin":
        return []
    try:
        import AVFoundation
    except ImportError:
        return []
    # Same list and order as OpenCV's AVFoundation backend (cap_avfoundation_mac.mm):
    # video and muxed devices, sorted by their unique ID.
    devices = list(AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo))
    devices += list(AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeMuxed))
    devices.sort(key=lambda d: str(d.uniqueID()))
    cameras = []
    for index, device in enumerate(devices):
        name = str(device.localizedName())
        device_type = str(device.deviceType()) if hasattr(device, "deviceType") else ""
        cameras.append(Camera(index, name, *classify(name, device_type)))
    return cameras


def preferred_camera(cameras: list[Camera]) -> int:
    """Index of the camera to use: the built-in webcam, else any camera that is not a phone."""
    for wanted in (lambda c: c.built_in, lambda c: not c.phone):
        for camera in cameras:
            if wanted(camera):
                return camera.index
    return 0
