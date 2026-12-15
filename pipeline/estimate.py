"""The pipeline's single entry point: ``estimate_bpm(video_path, method)``.

    from pipeline.estimate import estimate_bpm
    result = estimate_bpm("data/raw/UBFC-rPPG/subject1/vid.avi", "pos")
    # {"bpm": 71.8, "method": "pos", "quality_score": 0.91, "accepted": True,
    #  "reason": "", "wave": array([...])}

Steps: read frames -> find the face -> mean skin colour of each small skin patch per
frame -> pulse wave per patch (Green, CHROM or POS) -> filter -> combine the patches,
weighted by signal quality -> pulse rate -> quality check.

Finding the face is the slow part and is the same for every method, so the colour
signal of the most recent videos is cached: running all three methods on one video
reads it only once. Results are deterministic (same input, same output).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pipeline import bpm as bpm_mod
from pipeline.methods import get_method
from pipeline.quality import QualityReport, QualityThresholds, RecordingStats, assess
from pipeline.regions import FaceDetector, RegionSampler, create_detector
from pipeline.video import iter_frames, probe

MIN_FACE_SECONDS = 4.0  # below this there is too little signal to estimate anything
AGREEMENT_METHODS = ("chrom", "pos")  # compared for the "methods agree" check


@dataclass(frozen=True)
class Signals:
    """Everything measured from a video before any pulse method runs."""

    rgb: np.ndarray  # (N, 3) mean skin colour per frame; NaN where no face
    brightness: np.ndarray  # (N,) mean luma of the skin regions
    centres: np.ndarray  # (N, 2) face centre in pixels; NaN where no face
    eye_distance: np.ndarray  # (N,) face scale in pixels
    coverage: np.ndarray  # (N,) share of the skin regions inside the frame
    fps: float
    detector: str
    preview_frame: np.ndarray | None = None  # first frame with a face, BGR
    preview_regions: dict[str, np.ndarray] = field(default_factory=dict)
    patch_rgb: dict[str, np.ndarray] = field(default_factory=dict)  # (N, 3) per skin patch
    clipped: np.ndarray = field(default_factory=lambda: np.array([]))  # (N,) saturated skin share

    @property
    def n_frames(self) -> int:
        return len(self.rgb)

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps

    @property
    def face_found(self) -> np.ndarray:
        return np.all(np.isfinite(self.rgb), axis=1)


def extract_signals(
    video_path: str | Path,
    *,
    fps: float | None = None,
    max_seconds: float | None = None,
    detector: str | FaceDetector = "auto",
) -> Signals:
    """Read a video and return the per-frame skin colour and face position.

    ``detector`` is ``"auto"``, ``"mediapipe"``, ``"haar"`` or a detector object.
    Named detectors are cached by file, so repeated calls on the same unchanged
    video are instant.
    """
    if isinstance(detector, str):
        path = Path(video_path).resolve()
        return _extract_cached(str(path), _mtime(path), fps, max_seconds, detector)
    return _extract(Path(video_path), fps, max_seconds, detector)


def _mtime(path: Path) -> float:
    return os.stat(path).st_mtime if path.exists() else 0.0


@functools.lru_cache(maxsize=4)
def _extract_cached(
    path: str, mtime: float, fps: float | None, max_seconds: float | None, detector: str
) -> Signals:
    face_detector = create_detector(detector)
    try:
        return _extract(Path(path), fps, max_seconds, face_detector)
    finally:
        face_detector.close()


def _extract(path: Path, fps: float | None, max_seconds: float | None, detector: FaceDetector) -> Signals:
    info = probe(path, fps)
    sampler = RegionSampler()
    rgb, brightness, centres, scale, coverage, clipped = [], [], [], [], [], []
    patch_rgb: dict[str, list] = {}
    preview_frame, preview_regions = None, {}

    for timestamp, frame in iter_frames(path, max_seconds=max_seconds, fps=info.fps):
        geometry = detector.detect(frame, int(round(timestamp * 1000)))
        sample = sampler.sample(frame, geometry)
        if sample.rgb is None:
            rgb.append((np.nan,) * 3)
            centres.append((np.nan, np.nan))
        else:
            rgb.append(sample.rgb)
            centres.append(sample.centre)
            if preview_frame is None:
                preview_frame, preview_regions = frame.copy(), sample.regions
        for name in sample.patch_rgb.keys() | patch_rgb.keys():
            series = patch_rgb.setdefault(name, [(np.nan,) * 3] * (len(rgb) - 1))
            series.append(sample.patch_rgb.get(name, (np.nan,) * 3))
        brightness.append(sample.brightness)
        scale.append(sample.eye_distance)
        coverage.append(sample.coverage)
        clipped.append(sample.clipped)

    return Signals(
        rgb=np.asarray(rgb, dtype=np.float64).reshape(-1, 3),
        brightness=np.asarray(brightness, dtype=np.float64),
        centres=np.asarray(centres, dtype=np.float64).reshape(-1, 2),
        eye_distance=np.asarray(scale, dtype=np.float64),
        coverage=np.asarray(coverage, dtype=np.float64),
        fps=info.fps,
        detector=detector.name,
        preview_frame=preview_frame,
        preview_regions=preview_regions,
        patch_rgb={name: _pad(series, len(rgb)) for name, series in patch_rgb.items()},
        clipped=np.asarray(clipped, dtype=np.float64),
    )


def _pad(series: list, n: int) -> np.ndarray:
    """(n, 3) array of a patch's colours, NaN for frames where it was not seen."""
    out = np.full((n, 3), np.nan)
    out[: len(series)] = np.asarray(series, dtype=np.float64).reshape(-1, 3)
    return out


def recording_stats(signals: Signals) -> RecordingStats:
    """Summarise face coverage, lighting and movement for the quality check."""
    found = signals.face_found
    face_ratio = float(found.mean()) if signals.n_frames else 0.0
    brightness = float(np.nanmean(signals.brightness)) if found.any() else float("nan")

    # Head speed in eye distances per second, between consecutive frames with a face.
    steps = np.diff(signals.centres, axis=0)
    speed = np.hypot(steps[:, 0], steps[:, 1]) / signals.eye_distance[1:] * signals.fps
    speed = speed[np.isfinite(speed)]
    movement = float(np.percentile(speed, 95)) if speed.size else float("nan")
    in_frame = signals.coverage[found]
    face_in_frame = float(np.nanmean(in_frame)) if np.isfinite(in_frame).any() else float("nan")
    saturated = signals.clipped[found] if signals.clipped.size == signals.n_frames else np.array([])
    clipped = float(np.nanmean(saturated)) if np.isfinite(saturated).any() else 0.0
    return RecordingStats(face_ratio, brightness, movement, signals.duration_s, face_in_frame, clipped)


def _fill_gaps(rgb: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames where the face was missed."""
    filled = rgb.copy()
    index = np.arange(len(rgb))
    found = np.all(np.isfinite(rgb), axis=1)
    for channel in range(3):
        filled[:, channel] = np.interp(index, index[found], rgb[found, channel])
    return filled


MIN_PATCH_SHARE = 0.8  # a patch must be usable in this share of the frames with a face


def combined_pulse(signals: Signals, method: str) -> tuple[np.ndarray, dict[str, float]]:
    """Pulse wave of the whole face, from small skin patches weighted by quality.

    The forehead and cheeks are split into a grid of patches (``PATCH_GRID``), and each
    patch gives its own pulse wave. A patch with a clear pulse (high SNR) counts for more
    than one spoiled by shadow, hair, a glasses frame or a beard, instead of all skin
    pixels being averaged together. Weights are the SNR as a power ratio, so a patch
    10 dB clearer counts 10 times as much.

    Returns the combined wave and each patch's share of it (shares sum to 1). Falls
    back to the pooled colour of all regions when no patch was usable for long enough.
    """
    fps = signals.fps
    face_frames = signals.face_found.sum()
    minimum = max(MIN_FACE_SECONDS * fps, MIN_PATCH_SHARE * face_frames)
    colours = {
        name: rgb
        for name, rgb in signals.patch_rgb.items()
        if np.all(np.isfinite(rgb), axis=1).sum() >= minimum
    } or {"all": signals.rgb}
    waves, weights = [], []
    for rgb in colours.values():
        wave = bpm_mod.clean(get_method(method)(_fill_gaps(rgb), fps), fps)
        waves.append(wave)
        weights.append(10 ** (bpm_mod.estimate(wave, fps).snr_db / 10))
    shares = dict(zip(colours, np.asarray(weights) / np.sum(weights), strict=True))
    if len(waves) == 1:
        return waves[0], shares
    return bpm_mod.clean(np.average(waves, axis=0, weights=weights), fps), shares


@dataclass(frozen=True)
class PulseResult:
    """Full result of one method on one video (used by the scanner page)."""

    bpm: float  # NaN when no estimate was possible
    method: str
    quality: QualityReport
    accepted: bool
    reason: str
    wave: np.ndarray  # cleaned pulse wave (unit variance); empty if no estimate
    fps: float
    snr_db: float
    freqs: np.ndarray  # spectrum, Hz
    power: np.ndarray
    patch_weights: dict[str, float] = field(default_factory=dict)  # share of each skin patch

    def to_dict(self) -> dict:
        """The six fields agreed with the evaluation code."""
        return {
            "bpm": self.bpm if np.isnan(self.bpm) else round(self.bpm, 2),
            "method": self.method,
            "quality_score": self.quality.score,
            "accepted": self.accepted,
            "reason": self.reason,
            "wave": self.wave,
        }


def analyse(
    signals: Signals,
    method: str = "pos",
    *,
    quality_check: bool = True,
    thresholds: QualityThresholds | None = None,
) -> PulseResult:
    """Run one pulse method on extracted signals.

    With ``quality_check=False`` the quality score is still computed, but the
    reading is never rejected (used to measure what the check is worth).
    """
    method = method.strip().lower()
    get_method(method)  # validates the name
    stats = recording_stats(signals)
    found = signals.face_found
    empty = np.array([])

    if found.sum() < MIN_FACE_SECONDS * signals.fps:
        report = assess(stats, float("nan"), thresholds)
        reason = (
            "no face found in the video"
            if not found.any()
            else f"face visible for under {MIN_FACE_SECONDS:.0f} s"
        )
        return PulseResult(
            float("nan"),
            method,
            report,
            False,
            reason,
            empty,
            signals.fps,
            float("nan"),
            empty,
            empty,
        )

    def run(name: str) -> tuple[np.ndarray, bpm_mod.SpectrumEstimate, dict[str, float]]:
        pulse, shares = combined_pulse(signals, name)
        return pulse, bpm_mod.estimate(pulse, signals.fps), shares

    wave, spectrum, shares = run(method)
    # Agreement between CHROM and POS, which cancel noise in different ways, and the
    # method being judged: a Green reading must also land where CHROM and POS do.
    compared = {method: spectrum}
    compared.update({m: run(m)[1] for m in AGREEMENT_METHODS if m != method})
    rates = [s.bpm for s in compared.values()]
    spread = max(rates) - min(rates)
    report = assess(stats, spectrum.snr_db, thresholds, method_spread_bpm=spread)
    accepted = report.accepted or not quality_check
    reason = "" if accepted else report.reason
    return PulseResult(
        spectrum.bpm,
        method,
        report,
        accepted,
        reason,
        wave,
        signals.fps,
        spectrum.snr_db,
        spectrum.freqs,
        spectrum.power,
        shares,
    )


def estimate_bpm(
    video_path: str | Path,
    method: str = "pos",
    *,
    quality_check: bool = True,
    fps: float | None = None,
    max_seconds: float | None = None,
    detector: str = "auto",
    thresholds: QualityThresholds | None = None,
) -> dict:
    """Estimate the pulse rate of a face video.

    Args:
        video_path: a video file, or a folder of frame images (e.g. PURE).
        method: ``"green"``, ``"chrom"`` or ``"pos"``.
        quality_check: if False, never reject (the score is still reported).
        fps: frame rate override; needed for image folders not recorded at 30 fps.
        max_seconds: only use the start of the recording.
        detector: ``"auto"`` (MediaPipe, else Haar), ``"mediapipe"`` or ``"haar"``.
        thresholds: custom quality thresholds.

    Returns:
        ``{"bpm", "method", "quality_score", "accepted", "reason", "wave"}``.
        ``bpm`` is NaN (and ``accepted`` False) when the video has too little face
        to measure; ``reason`` says why.
    """
    signals = extract_signals(video_path, fps=fps, max_seconds=max_seconds, detector=detector)
    return analyse(signals, method, quality_check=quality_check, thresholds=thresholds).to_dict()


def main(argv: list[str] | None = None) -> None:
    """Command line: ``python -m pipeline VIDEO [--fps N] [--detector NAME]``."""
    import argparse

    from pipeline.methods import METHODS

    parser = argparse.ArgumentParser(
        prog="python -m pipeline", description="Estimate pulse rate from a face video."
    )
    parser.add_argument("video", help="video file, or a folder of frame images")
    parser.add_argument("--fps", type=float, default=None, help="frame rate override")
    parser.add_argument("--detector", choices=["auto", "mediapipe", "haar"], default="auto")
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args(argv)

    signals = extract_signals(args.video, fps=args.fps, max_seconds=args.max_seconds, detector=args.detector)
    print(
        f"{signals.n_frames} frames at {signals.fps:.1f} fps ({signals.duration_s:.1f} s), "
        f"face in {signals.face_found.mean():.0%} of frames, detector: {signals.detector}"
    )
    for method in METHODS:
        r = analyse(signals, method)
        status = "accepted" if r.accepted else f"rejected: {r.reason}"
        print(
            f"{method:<6} {r.bpm:6.1f} BPM  SNR {r.snr_db:5.1f} dB  quality {r.quality.score:.2f}  {status}"
        )
