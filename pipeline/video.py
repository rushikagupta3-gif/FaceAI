"""Video input: read frames from a video file or an image folder, and record from a webcam.

Frames are streamed one at a time so that long recordings never have to fit in memory.
A path can be a video file (for example UBFC-rPPG ``vid.avi``) or a folder of numbered
images (for example a PURE recording); for an image folder, pass the frame rate.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_FPS = 30.0
WARM_UP_SECONDS = 1.0  # webcams start dark while auto-exposure adjusts


class VideoReadError(RuntimeError):
    """Raised when a video or image folder cannot be opened or is empty."""


@dataclass(frozen=True)
class VideoInfo:
    """Basic facts about a recording."""

    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def _image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def probe(path: str | Path, fps: float | None = None) -> VideoInfo:
    """Return the frame rate, frame count and size of a video file or image folder.

    ``fps`` overrides the frame rate stored in the file. It is required for image
    folders, which carry no timing information; ``DEFAULT_FPS`` is used if it is missing.
    """
    path = Path(path)
    if path.is_dir():
        files = _image_files(path)
        if not files:
            raise VideoReadError(f"No images found in folder: {path}")
        first = cv2.imread(str(files[0]))
        if first is None:
            raise VideoReadError(f"Cannot read image: {files[0]}")
        height, width = first.shape[:2]
        return VideoInfo(fps or DEFAULT_FPS, len(files), width, height)

    if not path.is_file():
        raise VideoReadError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoReadError(f"Cannot open video: {path}")
        file_fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    rate = fps or (file_fps if file_fps and file_fps > 0 else DEFAULT_FPS)
    return VideoInfo(float(rate), count, width, height)


def iter_frames(
    path: str | Path, max_seconds: float | None = None, fps: float | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(timestamp_seconds, frame_bgr)`` for each frame, in order.

    Timestamps come from the frame index and the frame rate, so they are evenly
    spaced and identical on every run.
    """
    path = Path(path)
    info = probe(path, fps)
    max_frames = int(max_seconds * info.fps) if max_seconds else None

    if path.is_dir():
        for index, file in enumerate(_image_files(path)):
            if max_frames is not None and index >= max_frames:
                return
            frame = cv2.imread(str(file))
            if frame is None:
                raise VideoReadError(f"Cannot read image: {file}")
            yield index / info.fps, frame
        return

    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield index / info.fps, frame
            index += 1
    finally:
        capture.release()


def _open_writer(path: Path, fourcc: int, fps: float, width: int, height: int) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise VideoReadError(f"Cannot write video file: {path}")
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)  # high JPEG quality keeps colour detail
    return writer


def record_webcam(
    output_path: str | Path,
    seconds: float = 25.0,
    device: int = 0,
    on_progress: Callable[[float], None] | None = None,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> Path:
    """Record ``seconds`` of webcam video to ``output_path``; returns the file written.

    The clip is saved as Motion JPEG in an .avi file (the suffix is changed to .avi if
    needed). Every frame is compressed on its own. Formats such as MPEG-4 store a full
    picture only every few frames (every 12 with OpenCV's encoder) and small changes in
    between; that cycle shifts the skin colour slightly at frame rate / 12, which is
    2.5 Hz at 30 fps. It looks exactly like a 150 BPM pulse, and in tests on a webcam the
    methods locked onto it.

    Webcams often deliver fewer frames per second than they report, and a wrong frame
    rate shifts every pulse estimate. The clip is therefore recorded first, the real
    frame rate is measured from the clock, and the file is rewritten with that rate.
    ``on_progress`` receives a value from 0 to 1 while recording, and ``on_frame``
    receives each recorded frame (BGR), for example to show a live preview.
    """
    output_path = Path(output_path).with_suffix(".avi")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_name(output_path.stem + ".raw.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")

    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        raise VideoReadError(
            f"Cannot open webcam {device}. Check that no other app is using it and that "
            "the terminal has camera permission."
        )
    writer = None
    frames = 0
    try:
        nominal_fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        warm_up_end = time.monotonic() + WARM_UP_SECONDS
        while time.monotonic() < warm_up_end:  # let auto-exposure settle
            capture.read()
        start = time.monotonic()
        while (elapsed := time.monotonic() - start) < seconds:
            ok, frame = capture.read()
            if not ok:
                raise VideoReadError("The webcam stopped sending frames.")
            if writer is None:
                height, width = frame.shape[:2]
                writer = _open_writer(raw_path, fourcc, nominal_fps, width, height)
            writer.write(frame)
            frames += 1
            if on_frame:
                on_frame(frame)
            if on_progress:
                on_progress(min(elapsed / seconds, 1.0))
        elapsed = time.monotonic() - start
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames == 0:
        raise VideoReadError("No frames were recorded.")
    measured_fps = frames / elapsed

    # Second pass: rewrite with the measured frame rate.
    reader = cv2.VideoCapture(str(raw_path))
    writer = None
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = _open_writer(output_path, fourcc, measured_fps, width, height)
            writer.write(frame)
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        raw_path.unlink(missing_ok=True)
    if on_progress:
        on_progress(1.0)
    return output_path


def capture_frame(device: int = 0) -> np.ndarray:
    """Take one webcam picture (BGR), after letting the exposure settle."""
    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        raise VideoReadError(
            f"Cannot open webcam {device}. Check that no other app is using it and that "
            "the terminal has camera permission."
        )
    try:
        frame = None
        warm_up_end = time.monotonic() + WARM_UP_SECONDS
        while frame is None or time.monotonic() < warm_up_end:
            ok, frame = capture.read()
            if not ok:
                raise VideoReadError("The webcam did not send a picture.")
        return frame
    finally:
        capture.release()
