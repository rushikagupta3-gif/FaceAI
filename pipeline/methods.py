"""Pulse extraction methods: turn the mean skin colour of each frame into a pulse wave.

All three take an ``(N, 3)`` array of mean R, G, B values (one row per frame) and the
frame rate, and return a 1-D pulse signal of length N. The signal still contains drift
and noise; ``pipeline.bpm`` filters it and finds the pulse rate.

* **Green**: the green channel alone. Blood absorbs green light most strongly, so it
  carries the clearest pulse (Verkruysse et al., 2008). Simple, but sensitive to
  lighting changes and movement.
* **CHROM**: combines colour differences chosen to cancel the specular reflection
  that movement causes (de Haan and Jeanne, 2013).
* **POS**: projects the colour change onto the plane orthogonal to the skin tone,
  which removes changes in light intensity (Wang et al., 2017).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.ndimage import uniform_filter1d

from pipeline.bpm import bandpass

WINDOW_SECONDS = 1.6  # sliding window used by CHROM and POS (Wang et al., 2017)


def _check_input(rgb: np.ndarray, fps: float) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"Expected an (N, 3) RGB array, got shape {rgb.shape}")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("RGB signal contains NaN or infinite values")
    if np.any(rgb.mean(axis=0) <= 0):
        raise ValueError("RGB signal has a channel with no light")
    return rgb


def _window_length(n: int, fps: float) -> int:
    length = int(round(WINDOW_SECONDS * fps))
    if n < 2 * length:
        raise ValueError(
            f"Signal too short: {n} frames, need at least {2 * length} "
            f"({2 * WINDOW_SECONDS:.1f} s at {fps:.1f} fps)"
        )
    return length


def _window_starts(n: int, length: int) -> list[int]:
    """Half-overlapping windows, with a last window aligned to the end of the signal."""
    starts = list(range(0, n - length + 1, length // 2))
    if starts[-1] != n - length:
        starts.append(n - length)
    return starts


def green(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Green channel, divided by its local mean so slow brightness changes cancel out."""
    rgb = _check_input(rgb, fps)
    g = rgb[:, 1]
    local_mean = uniform_filter1d(g, size=_window_length(len(g), fps), mode="nearest")
    return g / local_mean - 1.0


def chrom(rgb: np.ndarray, fps: float) -> np.ndarray:
    """CHROM (de Haan and Jeanne, 2013).

    Each channel is divided by its local mean. Two colour differences are formed,
    X = 3R - 2G and Y = 1.5R + G - 1.5B, and band-pass filtered. In each window the
    pulse is X - alpha * Y, with alpha = std(X) / std(Y). Windows are joined with a
    Hann window (overlap-add).
    """
    rgb = _check_input(rgb, fps)
    n = len(rgb)
    length = _window_length(n, fps)
    norm = rgb / uniform_filter1d(rgb, size=length, axis=0, mode="nearest")
    r, g, b = norm[:, 0], norm[:, 1], norm[:, 2]
    x = bandpass(3 * r - 2 * g, fps)
    y = bandpass(1.5 * r + g - 1.5 * b, fps)

    pulse = np.zeros(n)
    hann = np.hanning(length)
    for start in _window_starts(n, length):
        xw, yw = x[start : start + length], y[start : start + length]
        alpha = xw.std() / yw.std() if yw.std() > 0 else 0.0
        s = xw - alpha * yw
        pulse[start : start + length] += hann * (s - s.mean())
    return pulse


# Projection matrix of the POS method (Wang et al., 2017, eq. 9).
_POS_PROJECTION = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])


def pos(rgb: np.ndarray, fps: float) -> np.ndarray:
    """POS, "plane orthogonal to skin" (Wang et al., 2017, Algorithm 1).

    In each window the colour is divided by its mean and projected onto two axes,
    S1 = G - B and S2 = -2R + G + B. The pulse is S1 + (std(S1) / std(S2)) * S2, and
    windows are joined by overlap-add.
    """
    rgb = _check_input(rgb, fps)
    n = len(rgb)
    length = _window_length(n, fps)
    pulse = np.zeros(n)
    for start in _window_starts(n, length):
        window = rgb[start : start + length]
        normalised = window / window.mean(axis=0)
        s1, s2 = _POS_PROJECTION @ normalised.T
        alpha = s1.std() / s2.std() if s2.std() > 0 else 0.0
        h = s1 + alpha * s2
        pulse[start : start + length] += h - h.mean()
    return pulse


METHODS: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "green": green,
    "chrom": chrom,
    "pos": pos,
}


def get_method(name: str) -> Callable[[np.ndarray, float], np.ndarray]:
    """Look up a method by name (case-insensitive): ``green``, ``chrom`` or ``pos``."""
    key = name.strip().lower()
    if key not in METHODS:
        raise ValueError(f"Unknown method '{name}'; choose from {', '.join(METHODS)}")
    return METHODS[key]
