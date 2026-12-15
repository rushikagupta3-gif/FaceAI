"""Face detection and skin regions (forehead, left cheek, right cheek).

Two face detectors are available behind one interface:

* ``MediaPipeDetector``: MediaPipe Face Landmarker (478 landmarks). Accurate and stable;
  needs a 3.6 MB model file, downloaded once into ``models/``.
* ``HaarDetector``: OpenCV's Haar cascade, bundled with OpenCV. No download needed;
  less precise. Used automatically if the MediaPipe model cannot be loaded.

The three skin regions (forehead and both cheeks) are rectangles. With MediaPipe they
are placed and sized from face-mesh landmarks, so they fit each person's face: the
forehead spans the eyebrows, and each cheek runs from just below the lower eyelid to the
tip of the nose, as wide as the eye. With the Haar detector, which only finds a face box,
they are placed at typical proportions instead. ``RegionSampler`` smooths the regions between
frames (jitter adds noise to the pulse signal), keeps only skin-coloured pixels inside
them and returns the average colour of each frame.
"""

from __future__ import annotations

import logging
import shutil
import ssl
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# MediaPipe Face Mesh landmark indices (subject's right and left eye corners).
RIGHT_EYE = (33, 133)
LEFT_EYE = (263, 362)

REGION_NAMES = ("forehead", "left_cheek", "right_cheek")

# Face-mesh landmarks (MediaPipe canonical face model) used to place the rectangles.
FOREHEAD_TOP = 10  # top of the forehead, near the hairline
BROWS = (70, 63, 105, 66, 107, 336, 296, 334, 293, 300)  # upper edge of both eyebrows
BROW_SPAN = (63, 293)  # outer part of each eyebrow: forehead width
RIGHT_EYE_CORNERS = (33, 133)  # outer, inner
LEFT_EYE_CORNERS = (263, 362)
RIGHT_LOWER_LID = (7, 163, 144, 145, 153, 154, 155)
LEFT_LOWER_LID = (249, 390, 373, 374, 380, 381, 382)
NOSE_TIP = 1
FACE_EDGES = (234, 454)  # right, left side of the face at cheekbone height
NOSE_WINGS = (129, 358)  # right, left side of the nose
MOUTH_CORNERS = (61, 291)  # right, left

REGION_COLOURS = {  # BGR, for drawing
    "forehead": (80, 200, 120),
    "left_cheek": (255, 170, 60),
    "right_cheek": (255, 170, 60),
}

# Each region is split into a grid of small patches (rows, columns). Every patch gives its
# own pulse wave, so a shadow, a strand of hair or a glasses frame spoils one patch only.
PATCH_GRID = {"forehead": (3, 4), "left_cheek": (3, 2), "right_cheek": (3, 2)}
CLIP_LEVEL = 254  # a channel this bright is saturated and cannot show the pulse
MIN_PATCH_SKIN = 0.5  # share of a patch that must be usable skin for it to count in a frame


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Box:
    """Axis-aligned rectangle in pixel coordinates (x1 and y1 exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    def clip(self, width: int, height: int) -> Box:
        return Box(
            min(max(self.x0, 0), width),
            min(max(self.y0, 0), height),
            min(max(self.x1, 0), width),
            min(max(self.y1, 0), height),
        )


@dataclass(frozen=True)
class FaceGeometry:
    """Where the face is in one frame.

    Always has both eye centres and the face's bounding box. ``landmarks`` holds all
    face-mesh points as an (M, 2) pixel array when the detector provides them.
    """

    right_eye: tuple[float, float]  # subject's right eye (left side of the image)
    left_eye: tuple[float, float]
    face_box: Box
    landmarks: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def eye_distance(self) -> float:
        return float(np.hypot(self.left_eye[0] - self.right_eye[0], self.left_eye[1] - self.right_eye[1]))

    @property
    def centre(self) -> tuple[float, float]:
        return (
            (self.right_eye[0] + self.left_eye[0]) / 2,
            (self.right_eye[1] + self.left_eye[1]) / 2,
        )


def _box_polygon(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]).round().astype(np.int32)


def skin_regions(geometry: FaceGeometry) -> dict[str, np.ndarray]:
    """Forehead and cheek rectangles, as (4, 2) int32 pixel polygons.

    With landmarks (MediaPipe), the rectangles are sized from the person's own face.
    Without them (Haar detector), they are placed relative to the eyes in multiples of
    the eye distance ``d``. Rectangles may extend past the frame; ``region_coverage``
    measures how much of them is inside it.
    """
    d = geometry.eye_distance
    if geometry.landmarks is not None:
        p = geometry.landmarks
        # Forehead: across the outer parts of the eyebrows, from just above the brows up to the top of the
        # face mesh, and at least half an eye distance tall. Seen from below (a laptop
        # camera under the face) the forehead looks short and the mesh top sits low, so
        # the minimum height keeps the box from shrinking to a strip. Hair inside it is
        # left out by the skin rule.
        brow_y = p[list(BROWS), 1].min()
        top_y = min(p[FOREHEAD_TOP, 1], brow_y - 0.5 * d)
        x0, x1 = sorted(p[list(BROW_SPAN), 0])
        regions = {"forehead": _box_polygon(x0, top_y, x1, brow_y - 0.06 * d)}
        # Cheeks: from just below the eye down to halfway between nose tip and mouth,
        # and from halfway to the side of the face across to just beside the nose.
        nose_y = p[NOSE_TIP, 1]
        sides = (
            ("right_cheek", RIGHT_EYE_CORNERS, RIGHT_LOWER_LID),
            ("left_cheek", LEFT_EYE_CORNERS, LEFT_LOWER_LID),
        )
        for (name, corners, lid), edge, wing, mouth in zip(
            sides, FACE_EDGES, NOSE_WINGS, MOUTH_CORNERS, strict=True
        ):
            outward = np.sign(p[corners[0], 0] - p[corners[1], 0])  # from nose towards ear
            outer_x = (p[corners[0], 0] + p[edge, 0]) / 2
            inner_x = p[wing, 0] + outward * 0.08 * d
            lid_y = p[list(lid), 1].max()
            bottom_y = (nose_y + p[mouth, 1]) / 2
            cx0, cx1 = sorted((outer_x, inner_x))
            regions[name] = _box_polygon(cx0, lid_y + 0.08 * d, cx1, bottom_y)
        return regions

    mx, my = geometry.centre
    regions = {"forehead": _box_polygon(mx - 0.45 * d, my - 0.95 * d, mx + 0.45 * d, my - 0.45 * d)}
    # Each cheek is as wide as its eye: 0.3 d to the outside, 0.2 d towards the nose.
    for name, (ex, _), outward in (
        ("right_cheek", geometry.right_eye, -1),
        ("left_cheek", geometry.left_eye, 1),
    ):
        xa, xb = sorted((ex + outward * 0.3 * d, ex - outward * 0.2 * d))
        regions[name] = _box_polygon(xa, my + 0.25 * d, xb, my + 0.7 * d)
    return regions


def patch_boxes(regions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Split each region rectangle into its grid of patches, named ``"forehead:0,1"``."""
    patches = {}
    for name, polygon in regions.items():
        rows, cols = PATCH_GRID.get(name, (1, 1))
        (x0, y0), (x1, y1) = polygon.min(axis=0), polygon.max(axis=0)
        xs, ys = np.linspace(x0, x1, cols + 1), np.linspace(y0, y1, rows + 1)
        for r in range(rows):
            for c in range(cols):
                patches[f"{name}:{r},{c}"] = _box_polygon(xs[c], ys[r], xs[c + 1], ys[r + 1])
    return patches


def _polygon_mask(polygon: np.ndarray, width: int, height: int):
    """Mask of a polygon restricted to the frame: ``(x0, y0, mask, total_pixels)``.

    ``mask`` covers the frame window ``[y0:y0+h, x0:x0+w]``; ``total_pixels`` is the
    polygon's full area in pixels, including any part outside the frame.
    """
    lo = polygon.min(axis=0)
    hi = polygon.max(axis=0) + 1
    full = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
    cv2.fillPoly(full, [polygon - lo], 1)
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(hi[0], width), min(hi[1], height)
    if x1 <= x0 or y1 <= y0:
        return x0, y0, np.zeros((0, 0), bool), int(full.sum())
    inside = full[y0 - lo[1] : y1 - lo[1], x0 - lo[0] : x1 - lo[0]].astype(bool)
    return x0, y0, inside, int(full.sum())


def region_coverage(geometry: FaceGeometry, width: int, height: int) -> float:
    """Share of the skin regions' area that lies inside the frame (1 = all of it).

    Low values mean the face is partly outside the picture, so part of what should
    be skin is missing and the colour signal is unreliable.
    """
    total = inside = 0
    for polygon in skin_regions(geometry).values():
        _, _, mask, area = _polygon_mask(polygon, width, height)
        total += area
        inside += int(mask.sum())
    return inside / total if total else 0.0


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #


class FaceDetector(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceGeometry | None:
        """Return the face in this frame, or None if there is none."""

    def close(self) -> None:
        """Release any resources."""


def _ssl_context() -> ssl.SSLContext:
    """Use certifi's certificates when available (python.org builds on macOS lack them)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Return the MediaPipe model path, downloading it on first use."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    log.info("Downloading the MediaPipe face model to %s", path)
    try:
        with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as response:
            with open(tmp, "wb") as out:
                shutil.copyfileobj(response, out)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the face model ({exc}). Download it manually:\n  curl -L -o {path} {url}"
        ) from exc
    return path


def geometry_from_landmarks(points: np.ndarray) -> FaceGeometry:
    """Face geometry from MediaPipe Face Mesh landmarks, as an (M, 2) pixel array."""

    def centre(indices: tuple[int, int]) -> tuple[float, float]:
        x, y = points[list(indices)].mean(axis=0)
        return float(x), float(y)

    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return FaceGeometry(
        centre(RIGHT_EYE),
        centre(LEFT_EYE),
        Box(int(x0), int(y0), int(x1), int(y1)),
        landmarks=points.astype(np.float64),
    )


class MediaPipeDetector:
    """MediaPipe Face Landmarker in video mode (tracks the face between frames)."""

    name = "mediapipe"

    def __init__(self, model_path: Path | None = None) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path or ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceGeometry | None:
        import mediapipe as mp

        timestamp_ms = max(timestamp_ms, self._last_ts + 1)  # must strictly increase
        self._last_ts = timestamp_ms
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        points = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
        return geometry_from_landmarks(points)

    def close(self) -> None:
        self._landmarker.close()


class HaarDetector:
    """OpenCV Haar cascade face detector, with eyes placed at typical proportions."""

    name = "haar"
    DETECT_WIDTH = 320  # detect on a downscaled frame for speed
    HOLD_FRAMES = 5  # reuse the last face for a few missed frames

    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Cannot load Haar cascade: {cascade_path}")
        self._last: FaceGeometry | None = None
        self._missed = 0

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceGeometry | None:
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, self.DETECT_WIDTH / width)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale) if scale < 1 else frame_bgr
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            self._missed += 1
            return self._last if self._missed <= self.HOLD_FRAMES else None
        x, y, w, h = (v / scale for v in max(faces, key=lambda f: f[2] * f[3]))
        eye_y = y + 0.38 * h
        geometry = FaceGeometry(
            (x + 0.30 * w, eye_y),
            (x + 0.70 * w, eye_y),
            Box(int(x), int(y), int(x + w), int(y + h)),
        )
        self._last, self._missed = geometry, 0
        return geometry

    def close(self) -> None:
        pass


_mediapipe_unavailable = False


def create_detector(kind: str = "auto") -> FaceDetector:
    """``"mediapipe"``, ``"haar"`` or ``"auto"`` (MediaPipe, falling back to Haar)."""
    if kind == "haar":
        return HaarDetector()
    if kind == "mediapipe":
        return MediaPipeDetector()
    if kind != "auto":
        raise ValueError(f"Unknown detector '{kind}'; use 'auto', 'mediapipe' or 'haar'")
    global _mediapipe_unavailable
    if not _mediapipe_unavailable:
        try:
            return MediaPipeDetector()
        except Exception as exc:  # missing model, no network, or mediapipe not installed
            _mediapipe_unavailable = True  # warn once, not for every video
            log.warning("MediaPipe face model unavailable (%s); using the Haar detector.", exc)
    return HaarDetector()


# --------------------------------------------------------------------------- #
# Sampling colour from the regions
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FrameSample:
    """What one frame contributes to the signal."""

    rgb: np.ndarray | None  # mean skin colour (R, G, B), or None if no face
    brightness: float  # mean luma of the regions, 0-255 (NaN if no face)
    centre: tuple[float, float] | None
    eye_distance: float  # face scale in pixels (NaN if no face)
    regions: dict[str, np.ndarray]
    coverage: float = float("nan")  # share of the regions inside the frame (NaN if no face)
    patch_rgb: dict[str, np.ndarray] = field(default_factory=dict)  # mean colour of each patch
    clipped: float = float("nan")  # share of skin pixels with a colour channel at 254 or 255


def skin_mask(patch_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of skin-coloured pixels (YCrCb rule of Chai and Ngan, 1999)."""
    ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


class RegionSampler:
    """Turns per-frame face geometry into a smoothed mean skin colour.

    ``smoothing`` is the weight of the newest frame when averaging the face position
    (all landmarks, or the eye centres) over time (1 = no smoothing). Lower values give
    steadier regions.
    """

    MIN_SKIN_FRACTION = 0.3  # below this, the skin rule is unreliable: use all pixels

    def __init__(self, smoothing: float = 0.3) -> None:
        self.smoothing = smoothing
        self._eyes: np.ndarray | None = None  # [rx, ry, lx, ly]
        self._landmarks: np.ndarray | None = None

    def _ema(self, previous: np.ndarray | None, current: np.ndarray) -> np.ndarray:
        if previous is None or previous.shape != current.shape:
            return current
        return self.smoothing * current + (1 - self.smoothing) * previous

    def _smooth(self, geometry: FaceGeometry) -> FaceGeometry:
        self._eyes = self._ema(self._eyes, np.array([*geometry.right_eye, *geometry.left_eye], float))
        rx, ry, lx, ly = self._eyes
        landmarks = None
        if geometry.landmarks is not None:
            self._landmarks = self._ema(self._landmarks, geometry.landmarks)
            landmarks = self._landmarks
        return FaceGeometry((rx, ry), (lx, ly), geometry.face_box, landmarks=landmarks)

    def sample(self, frame_bgr: np.ndarray, geometry: FaceGeometry | None) -> FrameSample:
        if geometry is None:
            return FrameSample(None, float("nan"), None, float("nan"), {})
        geometry = self._smooth(geometry)
        height, width = frame_bgr.shape[:2]
        regions = skin_regions(geometry)
        coverage = region_coverage(geometry, width, height)

        pixels, patch_rgb = [], {}
        for name, polygon in regions.items():
            x0, y0, inside, _ = _polygon_mask(polygon, width, height)
            if not inside.any():
                continue
            patch = frame_bgr[y0 : y0 + inside.shape[0], x0 : x0 + inside.shape[1]]
            skin = skin_mask(patch) & inside
            use = skin if skin.sum() >= self.MIN_SKIN_FRACTION * inside.sum() else inside
            pixels.append(patch[use].astype(np.float64))
            patch_rgb.update(_patch_colours(patch, use, (x0, y0), patch_boxes({name: polygon})))
        if not pixels:
            return FrameSample(None, float("nan"), geometry.centre, geometry.eye_distance, regions, coverage)

        all_pixels = np.concatenate(pixels)
        b, g, r = all_pixels.mean(axis=0)
        clipped = float((all_pixels >= CLIP_LEVEL).any(axis=1).mean())
        brightness = 0.299 * r + 0.587 * g + 0.114 * b
        return FrameSample(
            np.array([r, g, b]),
            float(brightness),
            geometry.centre,
            geometry.eye_distance,
            regions,
            coverage,
            patch_rgb,
            clipped,
        )


def _patch_colours(
    pixels_bgr: np.ndarray, use: np.ndarray, origin: tuple[int, int], patches: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Mean RGB of the usable pixels in each patch; patches with too little skin are left out."""
    x0, y0 = origin
    height, width = use.shape
    colours = {}
    for name, polygon in patches.items():
        (px0, py0), (px1, py1) = polygon.min(axis=0) - (x0, y0), polygon.max(axis=0) - (x0, y0)
        full_area = max((px1 - px0) * (py1 - py0), 1)
        xs, xe = max(px0, 0), min(px1, width)
        ys, ye = max(py0, 0), min(py1, height)
        if xe <= xs or ye <= ys:
            continue
        cell = use[ys:ye, xs:xe]
        if cell.sum() < MIN_PATCH_SKIN * full_area:
            continue
        b, g, r = pixels_bgr[ys:ye, xs:xe][cell].astype(np.float64).mean(axis=0)
        colours[name] = np.array([r, g, b])
    return colours


@dataclass(frozen=True)
class Framing:
    """Whether a face is well placed for a measurement, with advice if not."""

    ok: bool
    message: str
    regions: dict[str, np.ndarray]


MIN_FACE_SIZE = 0.12  # eye distance / frame width; the face then fills about 30% of the width
MAX_FACE_SIZE = 0.35  # above this the forehead or cheeks leave the picture


def check_framing(frame_bgr: np.ndarray, geometry: FaceGeometry | None) -> Framing:
    """Advice on face position and size, for a camera check before recording."""
    if geometry is None:
        return Framing(False, "No face found. Face the camera with your whole face visible.", {})
    height, width = frame_bgr.shape[:2]
    regions = skin_regions(geometry)
    size = geometry.eye_distance / width
    if region_coverage(geometry, width, height) < 0.9:
        return Framing(False, "Part of your face is outside the picture. Centre your face.", regions)
    if size < MIN_FACE_SIZE:
        return Framing(False, "Your face is too small. Move closer to the camera.", regions)
    if size > MAX_FACE_SIZE:
        return Framing(False, "You are too close. Move back a little.", regions)
    return Framing(True, "Good position. Keep still and record.", regions)


def draw_regions(frame_bgr: np.ndarray, regions: dict[str, np.ndarray]) -> np.ndarray:
    """Copy of the frame with the skin regions outlined (forehead green, cheeks blue)."""
    out = frame_bgr.copy()
    thickness = max(2, frame_bgr.shape[1] // 320)
    for name, polygon in regions.items():
        colour = REGION_COLOURS.get(name, (255, 255, 255))
        cv2.polylines(out, [polygon], True, colour, thickness, cv2.LINE_AA)
    return out


def draw_patch_map(frame_bgr: np.ndarray, regions: dict[str, np.ndarray], weights: dict[str, float]):
    """Copy of the frame with each patch shaded by its share of the pulse signal.

    Bright green patches carried a clear pulse; dark patches contributed little.
    """
    out = frame_bgr.copy()
    overlay = out.copy()
    top = max(weights.values(), default=0.0) or 1.0
    for name, polygon in patch_boxes(regions).items():
        share = weights.get(name, 0.0) / top
        cv2.fillPoly(overlay, [polygon], (40, int(60 + 195 * share), 40))
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for polygon in patch_boxes(regions).values():
        cv2.polylines(out, [polygon], True, (255, 255, 255), 1, cv2.LINE_AA)
    return out
