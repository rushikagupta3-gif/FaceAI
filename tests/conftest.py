"""Shared test helpers: synthetic skin-colour signals with a known pulse rate.

No real faces are used. A pulse is simulated as a tiny periodic colour change of a
skin tone, in the proportions blood absorbs light (strongest in green).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline.regions import Box, FaceGeometry  # noqa: E402

FPS = 30.0
SKIN_RGB = np.array([180.0, 130.0, 110.0])
PULSE_DIRECTION = np.array([0.33, 0.77, 0.53])  # relative pulse strength per channel


def synthetic_rgb(
    bpm: float,
    seconds: float = 20.0,
    fps: float = FPS,
    amplitude: float = 0.004,
    noise: float = 0.0005,
    flicker_hz: float | None = None,
    flicker_amplitude: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """(N, 3) mean skin colour with a pulse at ``bpm``.

    ``flicker_hz`` adds a lighting change of the same relative size in all three
    channels, as from a flickering lamp; good methods should ignore it.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    pulse = np.sin(2 * np.pi * bpm / 60.0 * t)
    relative = 1 + amplitude * pulse[:, None] * PULSE_DIRECTION
    relative += noise * rng.standard_normal((t.size, 3))
    light = 1 + 0.02 * np.sin(2 * np.pi * 0.05 * t)  # slow drift in brightness
    if flicker_hz:
        light = light + flicker_amplitude * np.sin(2 * np.pi * flicker_hz * t)
    return SKIN_RGB * relative * light[:, None]


class FixedFaceDetector:
    """Stand-in detector that reports a face at a fixed position."""

    name = "fixed"

    def __init__(self, width: int, height: int, present: bool = True) -> None:
        d = width * 0.3
        cx, cy = width / 2, height * 0.45
        self.geometry = FaceGeometry(
            (cx - d / 2, cy),
            (cx + d / 2, cy),
            Box(int(cx - d), int(cy - d), int(cx + d), int(cy + 1.5 * d)),
        )
        self.present = present

    def detect(self, frame_bgr, timestamp_ms):
        return self.geometry if self.present else None

    def close(self):
        pass


def write_frame_folder(
    folder: Path,
    bpm: float,
    seconds: float = 20.0,
    fps: float = FPS,
    size: tuple[int, int] = (96, 128),
    brightness: float = 1.0,
    amplitude: float = 0.01,
    seed: int = 0,
) -> Path:
    """Write a folder of PNG frames whose colour pulses at ``bpm``.

    Per-pixel noise dithers the colour so the tiny pulse survives 8-bit rounding,
    as sensor noise does in a real camera.
    """
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    colours = synthetic_rgb(bpm, seconds, fps, amplitude=amplitude, seed=seed) * brightness
    height, width = size
    for i, (r, g, b) in enumerate(colours):
        frame = np.empty((height, width, 3))
        frame[...] = (b, g, r)
        frame += rng.normal(0, 2.0, frame.shape)
        cv2.imwrite(str(folder / f"Image{i:05d}.png"), np.clip(frame, 0, 255).astype(np.uint8))
    return folder


@pytest.fixture
def pulse_folder(tmp_path: Path) -> Path:
    """20 s of frames with a 72 BPM pulse."""
    return write_frame_folder(tmp_path / "frames", bpm=72.0)
