"""Recording quality check: decide whether a pulse reading can be trusted.

Eight checks, each with a plain-language reason when it fails:

1. **Face found**: the face must be detected in most frames.
2. **Lighting**: the skin must be neither too dark nor overexposed.
3. **Movement**: the head must stay reasonably still.
4. **Signal strength**: the pulse must stand out from the noise (SNR).
5. **Length**: there must be enough recording to measure a rhythm.
6. **Face in frame**: the forehead and cheeks must be inside the picture.
7. **Methods agree**: the reading, CHROM and POS (which work differently) must find the same rate.
8. **Exposure**: few skin pixels may be at full brightness. A colour channel stuck at
   255 cannot change with the heartbeat (iPhone HDR video does this to red).

The thresholds are starting values. They are meant to be tuned on the dataset
results (compare the error of accepted and rejected readings) and can be
overridden by passing a ``QualityThresholds`` to ``assess``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class QualityThresholds:
    min_face_ratio: float = 0.90  # fraction of frames with a face
    min_brightness: float = 50.0  # mean luma of the skin regions, 0-255
    max_brightness: float = 220.0
    max_movement: float = 1.0  # 95th percentile head speed, eye distances per second
    min_snr_db: float = 1.0  # signal-to-noise ratio of the pulse
    min_duration_s: float = 10.0
    min_face_in_frame: float = 0.90  # share of the skin regions inside the picture
    max_method_spread_bpm: float = 10.0  # the reading, CHROM and POS must agree this closely
    max_clipped: float = 0.05  # share of skin pixels with a colour channel at full brightness


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    passed: bool
    score: float  # 0-1, how comfortably the check is met
    message: str  # why it failed; empty if it passed


@dataclass(frozen=True)
class QualityReport:
    score: float  # 0-1, mean of the check scores
    accepted: bool  # True only if every check passed
    reason: str  # failed checks, joined with "; "
    checks: list[Check] = field(default_factory=list)


@dataclass(frozen=True)
class RecordingStats:
    """Per-recording measurements the checks need (see ``pipeline.estimate``)."""

    face_ratio: float
    brightness: float
    movement: float
    duration_s: float
    face_in_frame: float = 1.0  # mean share of the skin regions inside the picture
    clipped: float = 0.0  # mean share of skin pixels with a colour channel at 254 or 255


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def assess(
    stats: RecordingStats,
    snr_db: float,
    thresholds: QualityThresholds | None = None,
    method_spread_bpm: float | None = None,
) -> QualityReport:
    """Run all checks and combine them into one score and one decision.

    ``method_spread_bpm`` is the range of the estimates from the method being judged,
    CHROM and POS. Independent methods that disagree mean the pulse is not clearly in
    the signal.
    If it is None (no estimate was possible), the agreement check is skipped.
    """
    t = thresholds or QualityThresholds()
    checks: list[Check] = []

    ok = stats.face_ratio >= t.min_face_ratio
    checks.append(
        Check(
            "face_found",
            stats.face_ratio,
            ok,
            float(np.clip(stats.face_ratio, 0, 1)),
            "" if ok else f"face found in only {stats.face_ratio:.0%} of frames",
        )
    )

    b = stats.brightness
    if not np.isfinite(b):
        checks.append(Check("lighting", b, False, 0.0, "no skin visible to measure lighting"))
    else:
        too_dark, too_bright = b < t.min_brightness, b > t.max_brightness
        distance = max(t.min_brightness - b, b - t.max_brightness, 0.0)
        message = (
            f"too dark (brightness {b:.0f}/255)"
            if too_dark
            else f"too bright or overexposed (brightness {b:.0f}/255)"
            if too_bright
            else ""
        )
        checks.append(
            Check(
                "lighting",
                b,
                not (too_dark or too_bright),
                float(np.clip(1 - distance / 50.0, 0, 1)),
                message,
            )
        )

    m = stats.movement
    ok = np.isfinite(m) and m <= t.max_movement
    checks.append(
        Check(
            "movement",
            m,
            bool(ok),
            float(np.clip(1 - m / (2 * t.max_movement), 0, 1)) if np.isfinite(m) else 0.0,
            "" if ok else "too much head movement",
        )
    )

    ok = np.isfinite(snr_db) and snr_db >= t.min_snr_db
    snr_score = (
        _sigmoid((snr_db - t.min_snr_db) / 2.0) if np.isfinite(snr_db) else (1.0 if snr_db > 0 else 0.0)
    )
    checks.append(
        Check(
            "signal_strength",
            snr_db,
            bool(ok),
            snr_score,
            "" if ok else f"pulse signal too weak (SNR {snr_db:.1f} dB)",
        )
    )

    ok = stats.duration_s >= t.min_duration_s
    checks.append(
        Check(
            "length",
            stats.duration_s,
            ok,
            float(np.clip(stats.duration_s / t.min_duration_s, 0, 1)),
            ""
            if ok
            else (f"recording too short ({stats.duration_s:.0f} s, need at least {t.min_duration_s:.0f} s)"),
        )
    )

    coverage = stats.face_in_frame
    ok = np.isfinite(coverage) and coverage >= t.min_face_in_frame
    checks.append(
        Check(
            "face_in_frame",
            coverage,
            bool(ok),
            float(np.clip(coverage, 0, 1)) if np.isfinite(coverage) else 0.0,
            "" if ok else "face partly outside the picture",
        )
    )

    clipped = stats.clipped
    ok = not np.isfinite(clipped) or clipped <= t.max_clipped
    checks.append(
        Check(
            "exposure",
            clipped,
            bool(ok),
            float(np.clip(1 - clipped / (2 * t.max_clipped), 0, 1)) if np.isfinite(clipped) else 1.0,
            ""
            if ok
            else (
                f"skin over-exposed ({clipped:.0%} of skin pixels at full brightness); on an "
                "iPhone turn off HDR video (Settings > Camera > Record Video), otherwise use softer light"
            ),
        )
    )

    if method_spread_bpm is not None:
        spread = method_spread_bpm
        ok = np.isfinite(spread) and spread <= t.max_method_spread_bpm
        checks.append(
            Check(
                "methods_agree",
                spread,
                bool(ok),
                float(np.clip(1 - spread / (2 * t.max_method_spread_bpm), 0, 1))
                if np.isfinite(spread)
                else 0.0,
                "" if ok else f"methods disagree by {spread:.0f} BPM, so the pulse is unclear",
            )
        )

    accepted = all(c.passed for c in checks)
    reason = "; ".join(c.message for c in checks if not c.passed)
    score = float(np.mean([c.score for c in checks]))
    return QualityReport(round(score, 3), accepted, reason, checks)
