"""Tests for recordings sent from the visitor's browser."""

import base64

import cv2
import numpy as np
import pytest
from conftest import FixedFaceDetector, synthetic_rgb

from app.browser_recorder import save_frames
from pipeline.estimate import analyse, extract_signals


def payload(frames, fps=30.0):
    jpegs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for f in frames]
    return {
        "fps": fps,
        "sizes": [len(j) for j in jpegs],
        "data": base64.b64encode(b"".join(jpegs)).decode(),
    }


def test_pulse_survives_browser_jpeg_frames(tmp_path):
    rng = np.random.default_rng(0)
    frames = [
        np.clip(rgb[::-1] + rng.normal(0, 2, (96, 128, 3)), 0, 255).astype(np.uint8)
        for rgb in synthetic_rgb(72.0, amplitude=0.01)
    ]
    folder = tmp_path / "frames"
    fps = save_frames(payload(frames), folder)
    signals = extract_signals(folder, fps=fps, detector=FixedFaceDetector(128, 96))
    assert analyse(signals, "pos", quality_check=False).bpm == pytest.approx(72.0, abs=3.0)


@pytest.mark.parametrize(
    "change",
    [{"fps": 0}, {"fps": float("nan")}, {"sizes": []}, {"sizes": [5, 5]}, {"data": "not base64!"}],
)
def test_bad_recordings_are_refused(tmp_path, change):
    frames = [np.full((8, 8, 3), 100, np.uint8)] * 3
    with pytest.raises(ValueError):
        save_frames({**payload(frames), **change}, tmp_path / "x")


def test_non_jpeg_data_is_refused(tmp_path):
    bad = {"fps": 30, "sizes": [4, 4], "data": base64.b64encode(b"abcdefgh").decode()}
    with pytest.raises(ValueError):
        save_frames(bad, tmp_path / "x")
