import cv2
import numpy as np
import pytest

import pipeline.video as video
from pipeline.video import VideoReadError, capture_frame, iter_frames, probe, record_webcam

REAL_CAPTURE = cv2.VideoCapture


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


CLOCK = FakeClock()


class FakeWebcam:
    """Webcam that reports 30 fps but really delivers 20 frames per second."""

    def __init__(self, device):
        self.device = device

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        CLOCK.now += 0.05  # one frame every 50 ms of (fake) time
        return True, np.full((48, 64, 3), 120, np.uint8)

    def release(self):
        pass


@pytest.fixture
def fake_webcam(monkeypatch):
    monkeypatch.setattr(video, "WARM_UP_SECONDS", 0.0)
    monkeypatch.setattr(video.time, "monotonic", CLOCK)
    monkeypatch.setattr(
        video.cv2, "VideoCapture", lambda src: FakeWebcam(src) if isinstance(src, int) else REAL_CAPTURE(src)
    )


def test_recording_uses_measured_frame_rate(tmp_path, fake_webcam):
    progress = []
    out = record_webcam(tmp_path / "clip.mp4", seconds=1.0, on_progress=progress.append)
    assert out.suffix == ".avi"  # saved as Motion JPEG, never MPEG-4
    info = probe(out)
    assert out.exists() and not (tmp_path / "clip.raw.avi").exists()
    assert info.fps == pytest.approx(20.0, abs=0.5)  # measured, not the 30 fps claimed
    assert info.frame_count == 20
    assert progress[-1] == 1.0


def test_missing_webcam_gives_clear_error(tmp_path, monkeypatch):
    class Closed(FakeWebcam):
        def isOpened(self):
            return False

    monkeypatch.setattr(video.cv2, "VideoCapture", Closed)
    with pytest.raises(VideoReadError, match="Cannot open webcam"):
        record_webcam(tmp_path / "clip.mp4", seconds=1.0)


def test_reading_a_video_file(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    for i in range(50):
        writer.write(np.full((48, 64, 3), i, np.uint8))
    writer.release()
    info = probe(path)
    assert info.fps == 25.0 and info.frame_count == 50 and (info.width, info.height) == (64, 48)
    frames = list(iter_frames(path, max_seconds=1.0))
    assert len(frames) == 25
    assert frames[1][0] == pytest.approx(1 / 25)


def test_missing_video_gives_clear_error(tmp_path):
    with pytest.raises(VideoReadError, match="not found"):
        probe(tmp_path / "nope.mp4")
    (tmp_path / "empty").mkdir()
    with pytest.raises(VideoReadError, match="No images"):
        probe(tmp_path / "empty")


def test_capture_frame_returns_one_picture(fake_webcam):
    frame = capture_frame()
    assert frame.shape == (48, 64, 3)


def test_recording_reports_each_frame(tmp_path, fake_webcam):
    seen = []
    record_webcam(tmp_path / "clip.mp4", seconds=0.5, on_frame=seen.append)
    assert len(seen) == 10


def test_recordings_are_saved_frame_by_frame(tmp_path, fake_webcam):
    # Motion JPEG: every frame is a full picture, so there is no repeating compression
    # cycle (MPEG-4's 12-frame cycle shows up as a false 150 BPM pulse at 30 fps).
    out = record_webcam(tmp_path / "clip.mp4", seconds=0.5)
    capture = cv2.VideoCapture(str(out))
    codec = int(capture.get(cv2.CAP_PROP_FOURCC))
    capture.release()
    assert codec.to_bytes(4, "little") == b"MJPG"
