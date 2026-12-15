"""End-to-end tests: frames on disk -> estimate_bpm-style result."""

import math
from dataclasses import replace

import numpy as np
import pytest
from conftest import FixedFaceDetector, synthetic_rgb, write_frame_folder

from pipeline.estimate import Signals, analyse, extract_signals, recording_stats
from pipeline.methods import METHODS
from pipeline.video import iter_frames, probe

AGREED_KEYS = {"bpm", "method", "quality_score", "accepted", "reason", "wave"}


def signals_for(folder, present=True):
    first = next(iter_frames(folder))[1]
    height, width = first.shape[:2]
    return extract_signals(folder, detector=FixedFaceDetector(width, height, present))


@pytest.mark.parametrize("method", list(METHODS))
def test_recovers_pulse_from_frames(pulse_folder, method):
    result = analyse(signals_for(pulse_folder), method)
    assert result.bpm == pytest.approx(72.0, abs=2.0)
    assert result.accepted, result.reason


def test_result_has_agreed_fields(pulse_folder):
    out = analyse(signals_for(pulse_folder), "POS").to_dict()
    assert set(out) == AGREED_KEYS
    assert out["method"] == "pos"
    assert isinstance(out["accepted"], bool)
    assert 0.0 <= out["quality_score"] <= 1.0
    assert len(out["wave"]) == 20 * 30


def test_no_face_gives_nan_with_reason(pulse_folder):
    out = analyse(signals_for(pulse_folder, present=False), "pos").to_dict()
    assert math.isnan(out["bpm"])
    assert out["accepted"] is False
    assert "no face" in out["reason"]
    # The evaluation runner rounds the value; NaN must survive that.
    assert math.isnan(round(float(out["bpm"]), 2))


def test_quality_check_can_be_switched_off(tmp_path):
    dark = write_frame_folder(tmp_path / "dark", bpm=72.0, brightness=0.25)
    signals = signals_for(dark)
    checked = analyse(signals, "pos")
    unchecked = analyse(signals, "pos", quality_check=False)
    assert not checked.accepted and "too dark" in checked.reason
    assert unchecked.accepted and unchecked.reason == ""
    assert unchecked.quality.score == checked.quality.score
    assert unchecked.bpm == checked.bpm


def test_results_are_repeatable(pulse_folder):
    a = analyse(signals_for(pulse_folder), "chrom").to_dict()
    b = analyse(signals_for(pulse_folder), "chrom").to_dict()
    assert a["bpm"] == b["bpm"]
    assert np.array_equal(a["wave"], b["wave"])


def test_frame_folder_uses_given_frame_rate(pulse_folder):
    assert probe(pulse_folder).fps == 30.0
    assert probe(pulse_folder, fps=25.0).fps == 25.0
    assert probe(pulse_folder).frame_count == 600


def test_still_face_has_low_movement(pulse_folder):
    stats = recording_stats(signals_for(pulse_folder))
    assert stats.face_ratio == 1.0
    assert stats.movement == pytest.approx(0.0, abs=1e-9)
    assert stats.duration_s == pytest.approx(20.0)


def test_face_partly_outside_frame_is_rejected(pulse_folder):
    first = next(iter_frames(pulse_folder))[1]
    height, width = first.shape[:2]
    detector = FixedFaceDetector(width, height)
    g = detector.geometry
    shift = height * 0.35  # move the face down so the cheeks leave the picture
    detector.geometry = type(g)(
        (g.right_eye[0], g.right_eye[1] + shift), (g.left_eye[0], g.left_eye[1] + shift), g.face_box
    )
    result = analyse(extract_signals(pulse_folder, detector=detector), "pos")
    assert not result.accepted
    assert "face partly outside the picture" in result.reason


def test_agreement_check_is_reported(pulse_folder):
    result = analyse(signals_for(pulse_folder), "green")
    agree = next(c for c in result.quality.checks if c.name == "methods_agree")
    assert agree.passed and agree.value < 2.0


def test_video_without_a_pulse_is_rejected(tmp_path):
    # Skin-coloured frames with camera noise but no heartbeat: there is nothing to
    # measure, so the reading must not be accepted, whatever the methods agree on.
    still = write_frame_folder(tmp_path / "still", bpm=72.0, amplitude=0.0)
    for method in METHODS:
        result = analyse(signals_for(still), method)
        assert not result.accepted


def _signals_with_regions(regions, fps=30.0):
    n = len(next(iter(regions.values())))
    pooled = np.mean(list(regions.values()), axis=0)
    return Signals(
        rgb=pooled,
        brightness=np.full(n, 150.0),
        centres=np.full((n, 2), 320.0),
        eye_distance=np.full(n, 90.0),
        coverage=np.ones(n),
        fps=fps,
        detector="test",
        patch_rgb=regions,
    )


def test_clear_region_counts_more_than_noisy_ones():
    # A clean pulse on the forehead; both cheeks spoiled (e.g. shadow or a beard).
    regions = {
        "forehead": synthetic_rgb(66.0, seconds=30, seed=1),
        "left_cheek": synthetic_rgb(66.0, seconds=30, noise=0.02, seed=2),
        "right_cheek": synthetic_rgb(66.0, seconds=30, noise=0.02, seed=3),
    }
    weighted = analyse(_signals_with_regions(regions), "pos")
    pooled_only = analyse(replace(_signals_with_regions(regions), patch_rgb={}), "pos")
    assert weighted.bpm == pytest.approx(66.0, abs=1.5)
    assert weighted.snr_db > pooled_only.snr_db + 3


def test_noise_in_every_region_is_still_rejected():
    regions = {
        name: synthetic_rgb(66.0, seconds=30, amplitude=0.0, noise=0.01, seed=seed)
        for seed, name in enumerate(("forehead", "left_cheek", "right_cheek"))
    }
    for method in METHODS:
        assert not analyse(_signals_with_regions(regions), method).accepted


def test_patches_are_recorded_per_frame(pulse_folder):
    signals = signals_for(pulse_folder)
    assert {name.split(":")[0] for name in signals.patch_rgb} == {"forehead", "left_cheek", "right_cheek"}
    assert len(signals.patch_rgb) == 24  # 3 x 4 forehead + 3 x 2 per cheek
    for colours in signals.patch_rgb.values():
        assert colours.shape == signals.rgb.shape


def test_patch_weights_are_reported(pulse_folder):
    result = analyse(signals_for(pulse_folder), "pos")
    assert len(result.patch_weights) == 24
    assert sum(result.patch_weights.values()) == pytest.approx(1.0)



def test_green_reading_must_agree_with_chrom_and_pos():
    # A lamp flickering at 55 BPM fools Green (one channel) but not CHROM and POS, which
    # cancel changes shared by all channels. The Green reading must then be rejected.
    colours = synthetic_rgb(105.0, seconds=30, flicker_hz=55 / 60, flicker_amplitude=0.02, seed=5)
    signals = _signals_with_regions({"forehead": colours})
    green, chrom = analyse(signals, "green"), analyse(signals, "chrom")
    assert green.bpm == pytest.approx(55.0, abs=2) and chrom.bpm == pytest.approx(105.0, abs=1.5)
    assert not green.accepted and "disagree" in green.reason
    assert chrom.accepted
